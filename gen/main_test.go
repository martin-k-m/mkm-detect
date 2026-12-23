package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"testing"

	"github.com/martin-k-m/quorum/internal/raft"
)

// Adding the two new faults must not change a single trace of the older kinds.
// The hash was taken from the generator as it was before they were added.
func TestOlderSeedsGiveTheSameTracesAsBefore(t *testing.T) {
	h := sha256.New()
	enc := json.NewEncoder(h)
	for seed := int64(0); seed < 64; seed++ {
		if err := enc.Encode(run(seed, kinds[seed%8], 400)); err != nil {
			t.Fatal(err)
		}
	}
	const before = "a82009ff556a3a5e2e488884c4ff0903ae6ed16ab044885cb7aee9fedb3d2eda"
	if got := fmt.Sprintf("%x", h.Sum(nil)); got != before {
		t.Fatalf("traces changed: %s", got)
	}
}

// The mechanism of early_commit, seen from the trace alone: a follower ends a
// tick with a commit index above everything any node in the leader role had.
func TestEarlyCommitPutsAFollowerAheadOfEveryLeader(t *testing.T) {
	ahead := func(tr Trace) bool {
		var led uint64
		var wasLeader [nodes]bool
		for _, tk := range tr.Ticks {
			// A leader can commit and lose its role within one tick, so the
			// nodes that led at the end of the last tick count too.
			for i, n := range tk.N {
				leads := raft.Role(n[0]) == raft.Leader
				if leads || wasLeader[i] {
					led = max(led, n[3])
				}
				wasLeader[i] = leads
			}
			for _, n := range tk.N {
				if raft.Role(n[0]) == raft.Follower && n[3] > led {
					return true
				}
			}
		}
		return false
	}
	seen := 0
	for seed := int64(0); seed < 100; seed++ {
		if ahead(run(seed, "healthy", 400)) {
			t.Fatalf("seed %d: a healthy follower is ahead of every leader", seed)
		}
		if tr := run(seed, "early_commit", 400); tr.Fired && ahead(tr) {
			seen++
		}
	}
	if seen == 0 {
		t.Fatal("no early_commit run shows a follower ahead of the leaders")
	}
}

func TestSameSeedSameTrace(t *testing.T) {
	for seed := int64(0); seed < 16; seed++ {
		a, b := run(seed, kinds[seed%8], 400), run(seed, kinds[seed%8], 400)
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("seed %d is not reproducible", seed)
		}
	}
}

// A label must not be readable from anything but the fault's own effect.
func TestFaultyRunMatchesHealthyRunUntilTheFaultActs(t *testing.T) {
	for _, kind := range slices.Concat(kinds[4:], newKinds) {
		fired := 0
		for seed := int64(0); seed < 40; seed++ {
			h, f := run(seed, "healthy", 400), run(seed, kind, 400)
			end := len(f.Ticks)
			if f.Fired {
				fired++
			}
			if f.FaultTick >= 0 {
				end = f.FaultTick
			}
			if !reflect.DeepEqual(h.Ticks[:end], f.Ticks[:end]) {
				t.Fatalf("%s seed %d differs before tick %d", kind, seed, end)
			}
			if f.Fired && reflect.DeepEqual(h.Ticks, f.Ticks) {
				t.Fatalf("%s seed %d: marked as fired but the trace is unchanged", kind, seed)
			}
		}
		if fired < 10 {
			t.Fatalf("%s fired in only %d of 40 runs", kind, fired)
		}
	}
}

func TestOnlyOneRestartLosesState(t *testing.T) {
	for _, kind := range []string{"amnesia", "lost_tail", "forgot_vote"} {
		for seed := int64(0); seed < 400; seed++ {
			if n := run(seed, kind, 400).faulted; n > 1 {
				t.Fatalf("%s seed %d: state lost at %d restarts", kind, seed, n)
			}
		}
	}
}

func TestDownNodeDoesNotChange(t *testing.T) {
	for seed := int64(0); seed < 40; seed++ {
		tr := run(seed, "healthy", 400)
		for i := 1; i < len(tr.Ticks); i++ {
			for n := range tr.Ticks[i].N {
				was, is := tr.Ticks[i-1].N[n], tr.Ticks[i].N[n]
				if was[5] == 0 && is[5] == 0 && was != is {
					t.Fatalf("seed %d tick %d: node %d changed while down", seed, i, n+1)
				}
			}
		}
	}
}

func TestEveryDeliveredMessageWasSent(t *testing.T) {
	for _, kind := range []string{"healthy", "false_ack", "early_commit"} {
		for seed := int64(0); seed < 40; seed++ {
			sent := map[[10]uint64]bool{}
			for i, tk := range run(seed, kind, 400).Ticks {
				for _, m := range tk.S {
					sent[m] = true
				}
				for _, m := range tk.M {
					if !sent[[10]uint64(m[:10])] {
						t.Fatalf("%s seed %d tick %d: delivered but never sent: %v", kind, seed, i, m)
					}
				}
			}
		}
	}
}

// A lie that is lost on the way changes nothing, even if the follower later
// says the same number honestly.
func TestALieCountsOnlyWhenItArrives(t *testing.T) {
	fired := 0
	for seed := int64(0); seed < 400; seed++ {
		f := run(seed, "false_ack", 400)
		if !f.Fired {
			continue
		}
		fired++
		h := run(seed, "healthy", 400)
		for i := range h.Ticks {
			h.Ticks[i].S, f.Ticks[i].S = nil, nil
		}
		if reflect.DeepEqual(h.Ticks, f.Ticks) {
			t.Fatalf("seed %d: marked as fired, but nothing that arrived differs", seed)
		}
	}
	if fired < 40 {
		t.Fatalf("only %d of 400 runs fired", fired)
	}
}

func TestHealthyRunsMakeProgress(t *testing.T) {
	for seed := int64(0); seed < 40; seed++ {
		tr := run(seed, "healthy", 400)
		if len(tr.Ticks[399].C) == 0 && tr.Ticks[399].N[0][3]+tr.Ticks[399].N[1][3]+tr.Ticks[399].N[2][3] == 0 {
			t.Fatalf("seed %d committed nothing", seed)
		}
		if tr.Fired {
			t.Fatalf("seed %d: healthy run marked as fired", seed)
		}
	}
}
