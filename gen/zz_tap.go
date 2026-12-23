package testsim

import "github.com/martin-k-m/quorum/internal/raft"

// AdvanceTapped is Advance with two additions. A node for which down is true
// does not tick and gets no messages, so it is really off. tap sees every
// message just before it is delivered and may change it. It is copied into a
// scratch checkout of quorum by run.sh and is not part of quorum itself.
// zz_tap_test.go checks that with no node down and a tap that changes nothing
// the run is the same as with Advance.
func (net *Network) AdvanceTapped(down func(uint64) bool, tap func(*raft.Message)) {
	net.clock++
	for _, id := range net.ids() {
		if !down(id) {
			net.Nodes[id].Tick()
		}
	}
	net.collect()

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
	net.collect()
}
