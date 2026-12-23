package testsim

import "github.com/martin-k-m/quorum/internal/raft"

// AdvanceTapped is Advance with three additions. A node for which down is true
// does not tick and gets no messages, so it is really off. sent sees every
// message as its node sends it, before the network can lose it, and may change
// it. tap does the same just before delivery. It is copied into a scratch
// checkout of quorum by run.sh and is not part of quorum itself.
// zz_tap_test.go checks that with no node down and hooks that change nothing
// the run is the same as with Advance.
func (net *Network) AdvanceTapped(down func(uint64) bool, sent, tap func(*raft.Message)) {
	net.clock++
	for _, id := range net.ids() {
		if !down(id) {
			net.Nodes[id].Tick()
		}
	}
	net.collectTapped(sent)

	var due, pending []inFlight
	for _, f := range net.queue {
		if f.deliverAt <= net.clock {
			due = append(due, f)
		} else {
			pending = append(pending, f)
		}
	}
	net.queue = pending
	for _, f := range due {
		if dst, ok := net.Nodes[f.msg.To]; ok && !down(f.msg.To) {
			m := f.msg
			tap(&m)
			dst.Step(m)
		}
	}
	net.collectTapped(sent)
}

// collectTapped is collect with the sent hook added. It must otherwise stay the
// same as collect, including the order of random draws.
func (net *Network) collectTapped(sent func(*raft.Message)) {
	for _, id := range net.ids() {
		for _, m := range net.Nodes[id].ReadMessages() {
			sent(&m)
			if net.down[[2]uint64{m.From, m.To}] {
				continue
			}
			if net.DropRate > 0 && net.rng.Float64() < net.DropRate {
				continue
			}
			copies := 1
			if net.DuplicateRate > 0 && net.rng.Float64() < net.DuplicateRate {
				copies = 2
			}
			delay := 0
			if net.MaxDelay > 0 {
				delay = net.rng.Intn(net.MaxDelay + 1)
			}
			for i := 0; i < copies; i++ {
				net.queue = append(net.queue, inFlight{msg: m, deliverAt: net.clock + delay})
			}
		}
	}
}
