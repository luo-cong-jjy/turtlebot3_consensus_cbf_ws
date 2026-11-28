"""Intent transport requires a stored producer and cannot lose the send log."""
from pathlib import Path
import ast,copy,io,json,threading,unittest
from types import SimpleNamespace
from collections import Counter
from test_cbf_formation_intent import validate_formation_intent


def method():
    p=Path(__file__).resolve().parents[1]/'tb3_controller_node_cbf.py';tree=ast.parse(p.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TurtleBot3CBFController')
    fn=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='publish_formation_intent'))
    module=ast.Module(body=[fn],type_ignores=[]);ast.fix_missing_locations(module)
    ns=dict(rospy=SimpleNamespace(get_time=lambda:10.1),validate_formation_intent=validate_formation_intent,
        Float64MultiArray=lambda **kw:SimpleNamespace(**kw),json=json)
    exec(compile(module,str(p),'exec'),ns);return ns['publish_formation_intent']


class IntentLifecycleChecks(unittest.TestCase):
    def node(self):
        packet=[1.,7.,10.,0.,0.,0.,0.,10.,3.,0.,0.,0.]
        sent=[];node=SimpleNamespace(closed=False,intent_pub=SimpleNamespace(publish=lambda msg:sent.append(msg.data)),
            worker_result=dict(sequence=7,record=dict(intent_proposal=packet)),intent_lock=threading.RLock(),
            intent_stream=io.StringIO(),intent_counts=Counter(),intent_last_sent=None,intent_last_sequence=-1)
        return node,sent

    def test_request_without_stored_source_is_not_published(self):
        node,sent=self.node();publish=method();publish(node,10.1)
        self.assertEqual(sent,[]);self.assertEqual(node.intent_counts['withheld_unrecorded_source'],1)

    def test_shutdown_flag_during_publish_still_preserves_sent_record(self):
        node,sent=self.node()
        def emit(msg):sent.append(msg.data);node.closed=True
        node.intent_pub.publish=emit;publish=method()
        publish(node,10.1,node.worker_result)
        self.assertEqual(len(sent),1);event=json.loads(node.intent_stream.getvalue())
        self.assertEqual(event['packet'],sent[0]);self.assertEqual(event['source_sequence'],7)


if __name__=='__main__':unittest.main()
