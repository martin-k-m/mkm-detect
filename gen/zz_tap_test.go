package testsim

import (
	"fmt"
	"testing"

	"github.com/martin-k-m/quorum/internal/raft"
)

func state(net *Network) string {
	s := ""
	for _, id := range net.ids() {
		n := net.Nodes[id]
		s += fmt.Sprintln(id, n.Role(), n.Term(), n.VotedFor(), n.Committed(), n.Entries())
	}
	return s
}

func TestTapMatchesAdvance(t *testing.T) {
	for seed := int64(0); seed < 50; seed++ {
		a, b := New(seed, 10, 3, 1, 2, 3, 4, 5), New(seed, 10, 3, 1, 2, 3, 4, 5)
		for _, n := range []*Network{a, b} {
			n.DropRate, n.DuplicateRate, n.MaxDelay = 0.1, 0.05, 2
		}
		for tick := 0; tick < 300; tick++ {
			if tick%4 == 0 {
				for _, id := range a.ids() {
					a.Propose(id, "x")
					b.Propose(id, "x")
				}
			}
			a.Advance()
			nothing := func(*raft.Message) {}
			b.AdvanceTapped(func(uint64) bool { return false }, nothing, nothing)
			if state(a) != state(b) {
				t.Fatalf("seed %d tick %d: tapped run differs", seed, tick)
			}
		}
	}
}
