# SPDX-License-Identifier: GPL-3.0-or-later

"""Replay complete frontend observations with bounded, timestamp-atomic transport."""
import csv, json, sys, time
from pathlib import Path
import rosbag, rospy
from sensor_msgs.msg import Image, PointCloud2
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import UInt64

def main():
    bagpath,out,backlog=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3])
    rospy.init_node('gold_observation_transport')
    kinds={'/image_for_gs':Image,'/depth_for_gs':Image,'/pose_for_gs':PoseStamped,'/points_for_gs':PointCloud2}
    pub={t:rospy.Publisher(t,k,queue_size=backlog) for t,k in kinds.items()}
    eos=rospy.Publisher('/timing/input_end',UInt64,queue_size=1,latch=True)
    started=time.monotonic()
    while not all(p.get_num_connections() for p in pub.values()):
        if time.monotonic()-started>180:raise TimeoutError('Mapper subscriptions unavailable')
        rospy.sleep(.1)
    pending={};count=0;progress=out/'raw/completed.csv'
    with (out/'transport.csv').open('w',buffering=1) as log,rosbag.Bag(bagpath) as bag:
        log.write('index,stamp_ns,monotonic_ns\n')
        for topic,msg,_ in bag.read_messages(topics=list(kinds)):
            stamp=msg.header.stamp.to_nsec();pending.setdefault(stamp,{})[topic]=msg
            if len(pending[stamp])!=4:continue
            while True:
                completed=max(0,len(progress.read_text().splitlines())-1) if progress.exists() else 0
                if count-completed<backlog:break
                if rospy.is_shutdown():raise RuntimeError('Interrupted replay')
                time.sleep(.01)
            messages=pending.pop(stamp)
            for t in ['/pose_for_gs','/points_for_gs','/depth_for_gs','/image_for_gs']:pub[t].publish(messages[t])
            log.write(f'{count},{stamp},{time.monotonic_ns()}\n');count+=1
        if pending or not count:raise RuntimeError('Incomplete or empty observation stream')
        eos.publish(UInt64(count))
    (out/'transport_complete.json').write_text(json.dumps({'frames':count,'wall_seconds':time.monotonic()-started}))
    while not rospy.is_shutdown():rospy.sleep(.2)
if __name__=='__main__':main()
