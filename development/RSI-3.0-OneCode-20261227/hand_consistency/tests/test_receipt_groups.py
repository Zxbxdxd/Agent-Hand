"""A direct execution is single-use. A private preview route may have trials."""
import unittest
from hand_consistency.audit import validate_groups


class GroupTest(unittest.TestCase):
    def test_one_preview_with_alternative_paths(self):
        for mode in ("retract","approach"):
            for successes in ([False,False,False],[False,True],[True]):
                commands=[dict(skill="preview_bimanual",args=dict(clearance_mode=mode),
                               output=dict(assessment=dict(feasible=successes[-1])))]
                validate_groups(commands,[dict(call=1,operation="preview",feasible=f) for f in successes])

    def test_rejects_replay_and_success_hidden_by_new_approval(self):
        for tool,mode,passes in [("move_bimanual",None,(False,False)),("preview_bimanual","direct",(False,True)),
                            ("preview_bimanual","approach",(True,False)),("preview_bimanual","retract",(True,True))]:
            command=dict(skill=tool,args=dict(clearance_mode=mode),output=dict(assessment=dict(feasible=passes[-1])))
            rows=[dict(call=1,operation="preview",feasible=f) for f in passes]
            with self.assertRaises(RuntimeError):validate_groups([command],rows)

    def test_disagrees_with_last_expansion(self):
        command=dict(skill="preview_bimanual",args=dict(clearance_mode="approach"),
                     output=dict(assessment=dict(feasible=True)))
        with self.assertRaises(RuntimeError):
            validate_groups([command],[dict(call=1,operation="preview",feasible=False)])
