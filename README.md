# TODO
- create path planning algorithm for robot
- consider dynamics of robot
    - how do you implement differentiable controls
      ie the robot cannot turn 180 degrees in one time step

# GOALS
1. Implement basic robot dynamics
2. Implement basic path planning
3. Consider the future trajectory of pedestrians in path planning
    - Plan paths across time, ie change pedestrian location based on current velocity and distance the robot has traveled
4. Optimize trajectory
5. Estimate pedestrians from the robot's perspective
    - EKF -> range sensors
    - create a pedestrian dynamics / measurement model
6. Estimate robot position from pedestrians
    - EKF SLAM
7. Add more realistic pedestrian trajectories
    - Noisy paths
    - Randomly changing velocities
    - Maybe take trajectories from a real dataset

# THOUGHTS
- Consider frequency of different algorithms, path planning might be more computationally intensive and want to run it slower. Maybe it can be flagged though to trigger a new path if it is discovered that a pedestrian might intersect with path
- How do we define intersection? Consider different algorithms -> cartesian distance, radius intersection, is it a discrete or continuous value, what are the safe areas around a robot and pedestrian, maybe consider covariance if using EKF
- How can we optimize a trajectory, this is when continuous intersection values might be helpful. Minimize time? distance traveled? How do we ensure safety -> apply constraints against pedestrian intersection.