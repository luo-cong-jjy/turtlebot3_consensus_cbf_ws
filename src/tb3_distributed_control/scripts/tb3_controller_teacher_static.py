#!/usr/bin/env python3
"""Run the verified teacher static controller; no current controller import."""
from cbf_teacher_static_snapshot import load_snapshot


if __name__=='__main__':
    modules=load_snapshot()
    import rospy
    rospy.init_node('tb3_teacher_static')
    controller=modules['teacher_cbf_controller'].TurtleBot3CBFController()
    rospy.spin()
