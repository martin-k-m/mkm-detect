package main

import (
	"reflect"
	"testing"
)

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
	for _, kind := range kinds[4:] {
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
	for _, kind := range []string{"amnesia", "lost_tail"} {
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
	for _, kind := range []string{"healthy", "false_ack"} {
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
