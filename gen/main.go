// Command quorum-trace runs quorum's deterministic simulator under a seeded
// schedule of normal trouble (loss, delay, partitions, restarts) and, for some
// runs, one injected fault. It writes one JSON trace per line. It does not
// change quorum's Raft code: faults are applied to restarts and to messages.
//
// The Go module is still called quorum; the repository is now mkm-raft.
package main

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"flag"
	"fmt"
	"hash/crc32"
	"io"
	"math/rand"
	"os"
	"slices"

	"github.com/martin-k-m/quorum/internal/raft"
	"github.com/martin-k-m/quorum/internal/testsim"
)

const (
	nodes         = 5
	electionTick  = 10
	heartbeatTick = 3
)

// kinds is indexed by seed%8, so every block of seeds is half healthy.
var kinds = [8]string{"healthy", "healthy", "healthy", "healthy", "amnesia", "lost_tail", "false_ack", "corrupt_entry"}

// newKinds were added after the detectors were built. No model is trained on
// them and no rule was written for them. They are never part of the seed%8 mix:
// ask for one with -kind, so older seeds give the same traces as before.
var newKinds = []string{"early_commit", "forgot_vote"}

// Tick is what a monitor recorded during one tick: every node's state, newly
// committed entries, and the delivered messages. Each message also carries the
// receiver's log length just before it arrived, which a real monitor could only
// get with a probe inside the node.
type Tick struct {
	// per node: role, term, vote, commit, last index, up, restarted
	N [][7]uint64 `json:"n"`
	// newly committed: node, index, term, checksum
	C [][4]uint64 `json:"c"`
	// delivered: type, from, to, term, log index, log term, commit, match, reject,
	// entries, and the receiver's log length just before delivery
	M [][11]uint64 `json:"m"`
	// sent: the same first ten fields for every message a node sent, including
	// ones the network then lost or has not delivered yet
	S [][10]uint64 `json:"s"`
}

// lieMark travels with a lying reply from the moment it is sent, so that only
// that message counts when it arrives. Raft does not read LogTerm on a reply,
// and the mark is cleared before the message is recorded or delivered.
const lieMark = ^uint64(0)

func record(m *raft.Message) [10]uint64 {
	return [10]uint64{uint64(m.Type), m.From, m.To, m.Term, m.LogIndex,
		m.LogTerm, m.Commit, m.Match, b2u(m.Reject), uint64(len(m.Entries))}
}

// Trace is one run. Only Ticks may be used as model input.
type Trace struct {
	Seed      int64  `json:"seed"`
	Kind      string `json:"kind"`
	Fired     bool   `json:"fired"`      // the fault changed something
	FaultTick int    `json:"fault_tick"` // first tick it showed, or -1
	Ticks     []Tick `json:"ticks"`
	faulted   int    // restarts that lost state, for the tests
}

type restart struct {
	at, down int
	node     uint64
	toLeader bool
}

type partition struct {
	from, to int
	side     []uint64
}

func b2u(b bool) uint64 {
	if b {
		return 1
	}
	return 0
}

type outage struct{ back, restart int }

// leader is the leader with the highest term among the nodes that are up.
func leader(net *testsim.Network, down map[uint64]outage) uint64 {
	var best, term uint64
	for id := uint64(1); id <= nodes; id++ {
		n := net.Nodes[id]
		if _, off := down[id]; !off && n.Role() == raft.Leader && n.Term() >= term {
			best, term = id, n.Term()
		}
	}
	return best
}

func run(seed int64, kind string, ticks int) Trace {
	// Two generators: the schedule is drawn the same way whatever the kind, so
	// a faulty run and a healthy run of one seed match until the fault acts.
	sched := rand.New(rand.NewSource(seed*7919 + 1))
	fault := rand.New(rand.NewSource(seed*104729 + 2))

	ids := []uint64{1, 2, 3, 4, 5}
	net := testsim.New(seed, electionTick, heartbeatTick, ids...)
	net.DropRate = sched.Float64() * 0.10
	net.DuplicateRate = sched.Float64() * 0.05
	net.MaxDelay = sched.Intn(3)

	restarts := make([]restart, 1+sched.Intn(3))
	for i := range restarts {
		restarts[i] = restart{
			at:       60 + i*90 + sched.Intn(60),
			down:     sched.Intn(25),
			node:     ids[sched.Intn(nodes)],
			toLeader: sched.Intn(2) == 0,
		}
	}
	var parts []partition
	for i, k := 0, sched.Intn(3); i < k; i++ {
		from := 40 + sched.Intn(ticks-120)
		perm := sched.Perm(nodes)
		parts = append(parts, partition{from, from + 25 + sched.Intn(50),
			[]uint64{ids[perm[0]], ids[perm[1]]}})
	}
	first := ids[sched.Intn(nodes)]

	bad := fault.Intn(len(restarts))     // which restart loses state
	lose := 1 + fault.Intn(8)            // entries lost by lost_tail
	victim := ids[fault.Intn(nodes)]     // the lying or corrupted node
	from := 60 + fault.Intn(ticks-180)   // message fault window
	until := from + 60 + fault.Intn(100) //

	tr := Trace{Seed: seed, Kind: kind, FaultTick: -1}
	// shown marks the first tick the fault is visible in the trace. fired also
	// marks that it reached another node or lost state.
	shown := func(t int) {
		if tr.FaultTick < 0 {
			tr.FaultTick = t
		}
	}
	fired := func(t int) {
		shown(t)
		tr.Fired = true
	}

	var committedByLeader uint64                 // highest commit index any leader has held or sent
	down := map[uint64]outage{}                  // nodes that are off, and which restart put them there
	var reported [nodes + 1]map[uint64][2]uint64 // committed index -> term, checksum
	for i := range reported {
		reported[i] = map[uint64][2]uint64{}
	}
	isDown := func(id uint64) bool {
		_, off := down[id]
		return off
	}
	net.Campaign(first)

	for t := 0; t < ticks; t++ {
		var restarted [nodes + 1]bool
		// Nodes that came back this tick without their vote, and what it was.
		var forgotTerm, forgotVote [nodes + 1]uint64
		for i := range restarts {
			r := &restarts[i]
			if t == r.at {
				if r.toLeader {
					if l := leader(net, down); l != 0 {
						r.node = l
					}
				}
				down[r.node] = outage{t + r.down, i}
			}
		}
		for _, id := range ids {
			o, off := down[id]
			if !off || o.back != t {
				continue
			}
			delete(down, id)
			restarted[id] = true
			clear(reported[id])
			old := net.Nodes[id]
			term, vote := old.Term(), old.VotedFor()
			entries := append([]raft.Entry(nil), old.Entries()[1:]...)
			fresh := raft.New(raft.Config{ID: id, Peers: ids,
				ElectionTick: electionTick, HeartbeatTick: heartbeatTick})
			forgot := o.restart == bad && kind == "forgot_vote" && vote != 0
			if forgot {
				// Term and log were written to disk, the vote was not.
				fresh.Restore(term, 0, entries)
			} else if o.restart == bad && kind == "amnesia" {
				if term > 0 {
					tr.faulted++
					fired(t)
				}
			} else {
				if o.restart == bad && kind == "lost_tail" && len(entries) > 0 {
					entries = entries[:max(0, len(entries)-lose)]
					tr.faulted++
					fired(t)
				}
				fresh.Restore(term, vote, entries)
			}
			net.Nodes[id] = fresh
			if forgot {
				forgotTerm[id], forgotVote[id] = term, vote
			}
		}

		// Links are rebuilt each tick from the nodes that are down and the
		// partitions that are open.
		net.Heal()
		for _, p := range parts {
			if t >= p.from && t < p.to {
				for _, a := range p.side {
					for _, b := range ids {
						if b != p.side[0] && b != p.side[1] {
							net.Cut(a, b)
						}
					}
				}
			}
		}
		for a := range down {
			for _, b := range ids {
				if a != b {
					net.Cut(a, b)
				}
			}
		}

		if sched.Float64() < 0.35 {
			if l := leader(net, down); l != 0 {
				net.Propose(l, fmt.Sprintf("k%d=%d", sched.Intn(16), t))
			}
		}

		tk := Tick{C: [][4]uint64{}, M: [][11]uint64{}, S: [][10]uint64{}}
		net.AdvanceTapped(isDown, func(m *raft.Message) {
			inWindow := t >= from && t < until
			lying := false
			if inWindow && kind == "false_ack" && m.Type == raft.MsgAppResp && m.From == victim && !m.Reject {
				// The follower claims more entries than it has, up to what the
				// leader has.
				lie := min(m.Match+1+uint64(fault.Intn(4)), net.Nodes[m.To].LastIndex())
				if lie > m.Match && lie > net.Nodes[victim].LastIndex() {
					m.Match = lie
					lying = true
					shown(t)
				}
			}
			// The commit index this message would honestly carry.
			honest := m.Commit
			if m.Type == raft.MsgApp {
				committedByLeader = max(committedByLeader, honest)
				// The leader tells the follower that everything in this message is
				// committed, without waiting for a majority to hold it.
				top := m.LogIndex + uint64(len(m.Entries))
				if inWindow && kind == "early_commit" && m.To == victim && top > m.Commit {
					m.Commit = top
					shown(t)
				}
			}
			tk.S = append(tk.S, record(m))
			if lying {
				m.LogTerm = lieMark
			}
		}, func(m *raft.Message) {
			inWindow := t >= from && t < until
			if m.Type == raft.MsgAppResp && m.LogTerm == lieMark {
				m.LogTerm = 0
				// Only a leader of the same term reads a reply.
				to := net.Nodes[m.To]
				if to.Role() == raft.Leader && to.Term() == m.Term {
					fired(t)
				}
			}
			if inWindow && kind == "corrupt_entry" && m.Type == raft.MsgApp && m.To == victim && fault.Float64() < 0.3 {
				for i := range m.Entries {
					if len(m.Entries[i].Data) > 0 {
						// Copy first: duplicated messages share these slices.
						es := append([]raft.Entry(nil), m.Entries...)
						d := append([]byte(nil), es[i].Data...)
						d[0] ^= 1
						es[i].Data = d
						m.Entries = es
						break
					}
				}
			}
			var got [11]uint64
			r := record(m)
			copy(got[:], r[:])
			got[10] = net.Nodes[m.To].LastIndex()
			tk.M = append(tk.M, got)
		})

		for _, id := range ids {
			n := net.Nodes[id]
			if n.Role() == raft.Leader && (kind != "early_commit" || id != victim) {
				committedByLeader = max(committedByLeader, n.Committed())
			}
		}
		// The faults count only once they changed something: a follower holding
		// as committed what no leader committed, or a vote still missing (or
		// given to another node) at the end of the tick, in the same term.
		if kind == "early_commit" && net.Nodes[victim].Committed() > committedByLeader {
			fired(t)
		}
		for _, id := range ids {
			n := net.Nodes[id]
			if forgotVote[id] != 0 && n.Term() == forgotTerm[id] && n.VotedFor() != forgotVote[id] {
				tr.faulted++
				fired(t)
			}
		}

		for _, id := range ids {
			n := net.Nodes[id]
			tk.N = append(tk.N, [7]uint64{uint64(n.Role()), n.Term(), n.VotedFor(),
				n.Committed(), n.LastIndex(), b2u(!isDown(id)), b2u(restarted[id])})
			// With a fault, commit can pass the end of a truncated log.
			top := min(n.Committed(), n.LastIndex())
			for _, e := range n.Entries() {
				if e.Index == 0 || e.Index > top {
					continue
				}
				// Report an entry once, and again if the node ever rewrites it.
				v := [2]uint64{e.Term, uint64(crc32.ChecksumIEEE(e.Data))}
				if reported[id][e.Index] != v {
					reported[id][e.Index] = v
					tk.C = append(tk.C, [4]uint64{id, e.Index, v[0], v[1]})
					// Every command starts with 'k', so 'j' is a changed one.
					// The fault counts once it is committed: before that
					// nothing in the trace shows it.
					if len(e.Data) > 0 && e.Data[0] == 'k'^1 {
						fired(t)
					}
				}
			}
		}
		tr.Ticks = append(tr.Ticks, tk)
	}
	return tr
}

func main() {
	start := flag.Int64("start", 0, "first seed")
	n := flag.Int64("n", 8, "number of seeds")
	ticks := flag.Int("ticks", 400, "ticks per run")
	out := flag.String("out", "traces.jsonl.gz", "output file, or - for standard output")
	only := flag.String("kind", "", "give every seed this kind (healthy: the same schedules with no fault)")
	flag.Parse()
	if *only != "" && !slices.Contains(kinds[:], *only) && !slices.Contains(newKinds, *only) {
		fmt.Fprintln(os.Stderr, "unknown kind:", *only)
		os.Exit(2)
	}

	var f io.WriteCloser = os.Stdout
	if *out != "-" {
		var err error
		if f, err = os.Create(*out); err != nil {
			panic(err)
		}
	}
	zw, _ := gzip.NewWriterLevel(f, gzip.BestSpeed)
	w := bufio.NewWriter(zw)
	enc := json.NewEncoder(w)
	for s := *start; s < *start+*n; s++ {
		kind := kinds[s%8]
		if *only != "" {
			kind = *only
		}
		if err := enc.Encode(run(s, kind, *ticks)); err != nil {
			panic(err)
		}
	}
	for _, err := range []error{w.Flush(), zw.Close(), f.Close()} {
		if err != nil {
			panic(err)
		}
	}
}
