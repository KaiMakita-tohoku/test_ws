"""Recording, nothing else. Needs ROS 2 (source /opt/ros/jazzy/setup.bash) and a running livox_ros_driver2 with xfer_format 0. Nothing is calculated or thrown away here; the robot is not moved.

  python3 -m lidar_static.record template KIND            print a condition to fill in (mounting, height, distance, cylinder)
  python3 -m lidar_static.record live --out data/NAME --seconds 40 --condition c.json --driver MID360_config.json [--topic /livox/lidar] [--imu /livox/imu]
  python3 -m lidar_static.record bag BAG --out data/NAME --condition c.json --driver MID360_config.json"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

from . import data as DA

HERE = pathlib.Path(__file__).parent


class Box:
    """Collects messages. Only copies; decoded at the end."""

    def __init__(self):
        self.clouds, self.imu, self.id = [], [], None

    def cloud(self, m, came):
        self.id = self.id or m.header.frame_id
        self.clouds.append((m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec, came, [(f.name, f.offset, f.datatype) for f in m.fields], m.point_step, bytes(m.data), m.is_bigendian))

    def turn(self, m, came):
        w, a = m.angular_velocity, m.linear_acceleration
        self.imu.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, w.x, w.y, w.z, a.x, a.y, a.z, came))

    def arrays(self):
        if not self.clouds:
            raise RuntimeError('no point cloud came: is the driver running, is the topic right (ros2 topic list), is the cable in?')
        L = [DA.decode(f, s, d, b) for _, _, f, s, d, b in self.clouds]
        i = np.array(self.imu, float).reshape(-1, 8)
        return {k: np.concatenate([x[k] for x in L]) for k in L[0]} | dict(frame=np.repeat(np.arange(len(L), dtype=np.uint32), [len(x['xyz']) for x in L]), head=np.array([c[0] for c in self.clouds], np.int64), came=np.array([c[1] for c in self.clouds], np.int64), imu=i[:, :7], imu_came=np.array([x[7] for x in self.imu], np.int64))


def store(a, box, how, condition):
    driver = json.load(open(a.driver)) if a.driver else None
    meta = dict(source='synthetic' if condition.get('synthetic') else how, frame_id=box.id, started_ns=box.clouds[0][1] if box.clouds else None, topic=a.topic, imu_topic=a.imu if box.imu else None, imu_note='acceleration as sent by the driver, unit not converted (the sensor sends g)', settings=driver, settings_note=None if driver else 'NOT GIVEN: nobody knows whether the driver turned the points', condition=condition)
    f = DA.save(a.out, box.arrays(), meta)
    print('stored', f)
    from . import check
    return 0 if check.show(DA.Recording(f)) else 2


def live(a, condition):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2
    rclpy.init()
    n, box = rclpy.create_node('lidar_static_record'), Box()
    q = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)      # also hears a reliable publisher
    n.create_subscription(PointCloud2, a.topic, lambda m: box.cloud(m, time.time_ns()), q)
    n.create_subscription(Imu, a.imu, lambda m: box.turn(m, time.time_ns()), q)
    begin = time.monotonic()
    try:
        while time.monotonic() - begin < a.wait and not box.clouds:          # the time counts from the first cloud
            rclpy.spin_once(n, timeout_sec=.1)
        end = time.monotonic() + a.seconds
        while box.clouds and time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=.1)
    finally:
        n.destroy_node(), rclpy.shutdown()
    return store(a, box, 'sensor', condition)


def bag(a, condition):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu, PointCloud2
    r, box = rosbag2_py.SequentialReader(), Box()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    kind = {t.name: t.type for t in r.get_all_topics_and_types()}
    if kind.get(a.topic) != 'sensor_msgs/msg/PointCloud2':
        raise RuntimeError(f'{a.topic} is {kind.get(a.topic)}, not a PointCloud2; the bag has {kind}')
    while r.has_next():
        topic, raw, came = r.read_next()
        if topic == a.topic:
            box.cloud(deserialize_message(raw, PointCloud2), came)
        elif topic == a.imu:
            box.turn(deserialize_message(raw, Imu), came)
    return store(a, box, 'bag', condition)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='do', required=True)
    s.add_parser('template').add_argument('kind', choices=DA.KINDS)
    for k in ('live', 'bag'):
        q = s.add_parser(k)
        if k == 'bag':
            q.add_argument('bag')
        else:
            q.add_argument('--seconds', type=float, default=40.), q.add_argument('--wait', type=float, default=10.)
        q.add_argument('--out', required=True), q.add_argument('--condition', required=True), q.add_argument('--driver')
        q.add_argument('--topic', default='/livox/lidar'), q.add_argument('--imu', default='/livox/imu')
    a = p.parse_args(argv)
    if a.do == 'template':
        print((HERE / 'templates' / f'{a.kind}.json').read_text())
        return 0
    return dict(live=live, bag=bag)[a.do](a, DA.check_condition(json.load(open(a.condition))))


if __name__ == '__main__':
    sys.exit(main())
