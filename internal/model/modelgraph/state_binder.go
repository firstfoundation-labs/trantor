package modelgraph

import (
	"fmt"

	"firstfoundation.si/trantor/internal/modeldescriptor"
)

func BindStateContracts(g *Graph) ([]modeldescriptor.StateContract, error) {
	if err := Validate(g); err != nil {
		return nil, err
	}
	steps, err := ExpandLayerSchedule(g)
	if err != nil {
		return nil, err
	}
	var raw []modeldescriptor.StateContract
	for _, st := range steps {
		blk := g.Blocks[st.BlockName]
		for _, op := range blk.Ops {
			switch op.Kind {
			case OpAttn:
				pid := fmt.Sprintf("%s.%s", st.StateProducerID, op.Name)
				if op.Attn.SlidingWindow > 0 {
					raw = append(raw, modeldescriptor.StateContract{
						ProducerID:         pid,
						Kind:               "sliding_kv_cache",
						CoordSystem:        modeldescriptor.CoordSystemWindowOffset,
						Consumers:          []modeldescriptor.StateConsumerDemand{{ConsumerID: pid + ".decode", Retention: modeldescriptor.RetentionWindow, WindowSize: op.Attn.SlidingWindow}},
						RecoverabilityKind: modeldescriptor.RecoverabilityCompleteHistory,
					})
				} else {
					raw = append(raw, modeldescriptor.StateContract{
						ProducerID:         pid,
						Kind:               "kv_cache",
						CoordSystem:        modeldescriptor.CoordSystemTokenPosition,
						Consumers:          []modeldescriptor.StateConsumerDemand{{ConsumerID: pid + ".decode", Retention: modeldescriptor.RetentionFullPrefix}},
						RecoverabilityKind: modeldescriptor.RecoverabilityCompleteHistory,
					})
				}
			case OpGDN:
				pid := fmt.Sprintf("%s.%s", st.StateProducerID, op.Name)
				raw = append(raw, modeldescriptor.StateContract{
					ProducerID:         pid,
					Kind:               "gdn_recurrent_state",
					CoordSystem:        modeldescriptor.CoordSystemRecurrentStep,
					Consumers:          []modeldescriptor.StateConsumerDemand{{ConsumerID: pid + ".step", Retention: modeldescriptor.RetentionNewestOnly}},
					RecoverabilityKind: modeldescriptor.RecoverabilitySnapshotOnly,
				})
			case OpMLA:
				pid := fmt.Sprintf("%s.%s", st.StateProducerID, op.Name)
				raw = append(raw, modeldescriptor.StateContract{
					ProducerID:         pid,
					Kind:               "mla_latent_kv",
					CoordSystem:        modeldescriptor.CoordSystemTokenPosition,
					Consumers:          []modeldescriptor.StateConsumerDemand{{ConsumerID: pid + ".decode", Retention: modeldescriptor.RetentionFullPrefix}},
					RecoverabilityKind: modeldescriptor.RecoverabilityCompleteHistory,
				})
			}
		}
	}
	if g.Schedule.Mode == ScheduleLoop && g.Schedule.Loop != nil {
		raw = append(raw, modeldescriptor.StateContract{
			ProducerID:         "loop.core.state",
			Kind:               "loop_recurrent_state",
			CoordSystem:        modeldescriptor.CoordSystemRecurrentStep,
			Consumers:          []modeldescriptor.StateConsumerDemand{{ConsumerID: "loop.core.iter", Retention: modeldescriptor.RetentionNewestOnly}},
			RecoverabilityKind: modeldescriptor.RecoverabilityClosedBlockBoundary,
		})
	}
	return modeldescriptor.NormalizeStateContracts(raw)
}

func BindDescriptor(g *Graph, d modeldescriptor.Descriptor) (modeldescriptor.Descriptor, error) {
	contracts, err := BindStateContracts(g)
	if err != nil {
		return modeldescriptor.Descriptor{}, err
	}
	d.StateContracts = contracts
	d = modeldescriptor.BindFakNative(d)
	if err := modeldescriptor.Validate(d); err != nil {
		return modeldescriptor.Descriptor{}, err
	}
	return d, nil
}
