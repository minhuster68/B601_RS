# Ordered position command plus explicit hold groups. Units: arm rad, gripper m.
std_msgs/Header header
string[] joint_names
float64[7] positions
bool hold_arm
bool hold_gripper
