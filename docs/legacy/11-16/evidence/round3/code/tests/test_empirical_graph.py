import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from diagnostics.empirical_graph import build,EmpiricalGraph


class EmpiricalConnectivityTest(unittest.TestCase):
    def test_directions_and_episode_boundaries_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);artifact=root/'model';artifact.mkdir();data=root/'data';data.mkdir()
            states=np.asarray([[0.,0.],[.2,0.],[.6,0.],[2.,0.],[2.6,0.]],np.float32)
            np.savez(data/'pointmaze-test.npz',observations=states,terminals=[False,False,True,False,True])
            (artifact/'flags.json').write_text(json.dumps({'dataset_dir':str(data)}))
            (root/'inventory.json').write_text(json.dumps({'selected':[{'artifacts':str(artifact),'env':'pointmaze-test'}]}))
            (root/'config.json').write_text(json.dumps({'graph_bin_width':.5,'graph_min_edge_observations':1}))
            meta=build(root);graph=EmpiricalGraph(root)
            self.assertEqual(meta['directed_edges'],2)
            self.assertTrue(graph.pair(states[0],states[2])['graph_reachable'])
            self.assertFalse(graph.pair(states[2],states[0])['graph_reachable'])
            self.assertFalse(graph.pair(states[0],states[4])['graph_reachable'])
            self.assertEqual(graph.pair(states[0],states[2])['same_trajectory_coarse_witnesses'],1)
            self.assertEqual(graph.pair(states[2],states[0])['same_trajectory_coarse_witnesses'],0)
            self.assertTrue(all(any(np.array_equal(node,s) for s in states) for node in graph.nodes))
            target,found=graph.command(states[0],states[2]);self.assertTrue(found)
            np.testing.assert_equal(target,states[2])


if __name__=='__main__':unittest.main()
