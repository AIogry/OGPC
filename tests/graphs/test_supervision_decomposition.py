"""Scientific contracts for data provenance and route decomposition."""
import itertools
import unittest
import numpy as np
from impls.legacy.utils.supervision_decomposition import (
    episode_layout, map_observations, compress_walk, erase_loops,
    read_route, arc_target_indices, original_arc_prefix,
    canonical_paths, recover_path, minimum_episode_switches)


class DecompositionContracts(unittest.TestCase):
    def test_episode_boundaries_and_arc(self):
        s=np.array([[0.,0.],[2.,0.],[3.,0.],[100.,0.],[101.,0.]])
        terminals=np.array([0,0,1,0,1],bool)
        _,ends,episode=episode_layout(terminals)
        np.testing.assert_array_equal(ends,[2,4]);np.testing.assert_array_equal(episode,[0,0,0,1,1])
        prefix=original_arc_prefix(s,terminals)
        np.testing.assert_array_equal(prefix,[0,2,3,3,4])
        np.testing.assert_array_equal(arc_target_indices(prefix,np.array([0,1,3]),np.array([2,2,4]),4),[2,2,4])

    def test_actual_bins_not_nearest_representatives(self):
        bins=np.array([[0,0],[1,0]])
        np.testing.assert_array_equal(map_observations(np.array([[.49,0],[.51,0]]),bins,.5),[0,1])
        with self.assertRaises(ValueError):map_observations(np.array([[2.,0]]),bins,.5)

    def test_loop_erasure_preserves_real_edge_witnesses(self):
        seq=np.array([0,0,1,2,1,1,3,4,3,5])
        nodes,times,edges=compress_walk(seq,100)
        result,occ,witness,events=erase_loops(nodes,times,edges)
        np.testing.assert_array_equal(result,[0,1,3,5])
        np.testing.assert_array_equal(witness,[101,105,108])
        for a,b,i in zip(result[:-1],result[1:],witness):
            self.assertEqual((seq[i-100],seq[i-99]),(a,b))
        self.assertEqual(events.tolist(),[[102,104,1],[106,108,1]])

    def test_common_readout_and_overshoot(self):
        nodes=np.array([[0.,0.],[2.,0.],[5.,0.],[7.,0.]])
        label,node,length,step=read_route(nodes[0],np.array([7.1,0.]),[0,1,2,3],nodes,4)
        np.testing.assert_array_equal(label,[5.,0.]);self.assertEqual((node,length,step),(2,5.,2))
        label,*_=read_route(nodes[0],np.array([2.1,0.]),[0,1],nodes,4)
        np.testing.assert_array_equal(label,[2.1,0.])
        label,*_=read_route(nodes[0],np.array([.2,0.]),[0],nodes,4)
        np.testing.assert_array_equal(label,[.2,0.])

    def test_directed_paths_equal_ties_and_disconnect(self):
        a=np.array([0,0,1,2]);b=np.array([2,1,3,3]);c=np.ones(4)
        d,nxt=canonical_paths(5,a,b,c,[3])
        np.testing.assert_array_equal(recover_path(nxt[0],0,3),[0,2,3])
        _,reordered=canonical_paths(5,a[::-1],b[::-1],c[::-1],[3])
        np.testing.assert_array_equal(nxt,reordered)
        self.assertEqual(len(recover_path(nxt[0],4,3)),0)
        self.assertEqual(d[0,0],2.)
        # Removing an unsupported episode edge must remove that route.
        _,single=canonical_paths(5,a[[0,3]],b[[0,3]],c[[0,3]],[3])
        np.testing.assert_array_equal(recover_path(single[0],0,3),[0,2,3])

    def test_minimum_switches_against_exhaustive_dynamic_program(self):
        rng=np.random.default_rng(18)
        for _ in range(200):
            support=rng.integers(1,16,size=int(rng.integers(1,9))).tolist()
            dp={e:0 for e in range(4) if support[0]&(1<<e)}
            for bits in support[1:]:
                dp={e:min(cost+(old!=e) for old,cost in dp.items()) for e in range(4) if bits&(1<<e)}
            switches,segments,intersection=minimum_episode_switches(support)
            self.assertEqual(switches,min(dp.values()))
            for lo,hi,episode in segments:
                self.assertTrue(all(bits&(1<<episode) for bits in support[lo:hi]))
            common=support[0]
            for bits in support[1:]:common &= bits
            self.assertEqual(intersection,common.bit_count())

    def test_exhaustive_single_episode_pool_keeps_whole_path_constraint(self):
        from impls.legacy.utils.supervision_decomposition_pool import merge_episode
        best=np.full((5,5),np.inf);owner=np.full((5,5),-1,np.int16);count=np.zeros((5,5),np.int16)
        # The global graph can combine0->2 from episode1 and2->4 from
        # episode0, but neither episode contains that whole short route.
        a0=np.array([0,1,2]);b0=np.array([1,2,4]);cost0=np.array([4.,3.,1.])
        a1=np.array([0,2,3]);b1=np.array([2,3,4]);cost1=np.array([2.,3.,4.])
        d0,_=canonical_paths(5,a0,b0,cost0,np.arange(5))
        d1,_=canonical_paths(5,a1,b1,cost1,np.arange(5))
        merge_episode(best,owner,count,np.arange(5),d0,0)
        merge_episode(best,owner,count,np.arange(5),d1,1)
        self.assertEqual(best[4,0],8.);self.assertEqual(owner[4,0],0);self.assertEqual(count[4,0],2)
        combined,_=canonical_paths(5,np.r_[a0,a1],np.r_[b0,b1],np.r_[cost0,cost1],np.arange(5))
        self.assertEqual(combined[4,0],3.)
        self.assertEqual(owner[0,0],0)  # Earlier episode wins equal costs.
        self.assertEqual(owner[0,4],-1)  # Reverse path remains unreachable.


if __name__=='__main__':unittest.main()
