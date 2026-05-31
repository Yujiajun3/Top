#!/usr/bin/env python
import rospy
from nav_msgs.msg import Odometry

def publish_odometry():
    rospy.init_node('odometry_publisher', anonymous=True)
    pub = rospy.Publisher('/ekf/ekf_odom', Odometry, queue_size=10)
    rate = rospy.Rate(10)  # 1Hz 发送频率

    while not rospy.is_shutdown():
        # 创建 Odometry 消息
        odom_msg = Odometry()
        odom_msg.header.stamp = rospy.Time.now()  # 只设置时间戳

        # 发布消息
        pub.publish(odom_msg)
        rospy.loginfo("Published odometry with timestamp: %s", odom_msg.header.stamp)

        rate.sleep()

if __name__ == '__main__':
    try:
        publish_odometry()
    except rospy.ROSInterruptException:
        pass