# GOALS
1. Implement basic robot dynamics
2. DONE Implement basic path planning
3. DONE Consider the future trajectory of pedestrians in path planning
    - Plan paths across time, ie change pedestrian location based on current velocity and distance the robot has traveled
4. DONE Update grid with continuous weighted values
    - Prefer paths further from pedestrians
5. Improve collision checking
    - Consider robots physical boundaries
6. Optimize trajectory for smooth dynamics
    - DONE Create a convex feasibles set of corridors
    - DONE Get CVXPY working to optimize path
    - Add constraint to vector at current position to ensure continuous motion
    - Optimize for smooth velocity profile?
    - Consider other costs such as velocity, acceleration, path length
    - Look into reducing boot time for CVXPY with parameters
7. Estimate pedestrians from the robot's perspective
    - EKF -> range sensors
    - create a pedestrian dynamics / measurement model
    - Alter the alg to compute path only n steps ahead 
8. Estimate robot position from pedestrians
    - EKF SLAM
9. Add more realistic pedestrian trajectories
    - Noisy paths
    - Randomly changing velocities
    - Maybe take trajectories from a real dataset
10. Optimize for real runtime
    - Look into A* variations => D*

# THOUGHTS
- Consider frequency of different algorithms, path planning might be more computationally intensive and want to run it slower. Maybe it can be flagged though to trigger a new path if it is discovered that a pedestrian might intersect with path
- How do we define intersection? Consider different algorithms -> cartesian distance, radius intersection, is it a discrete or continuous value, what are the safe areas around a robot and pedestrian, maybe consider covariance if using EKF
- How can we optimize a trajectory, this is when continuous intersection values might be helpful. Minimize time? distance traveled? How do we ensure safety -> apply constraints against pedestrian intersection.

# REFERENCES
- Convex Feasible Set Path Smoothing Method:
https://www.cs.cmu.edu/~cliu6/files/acc17.pdf

- A* Algorithm:
https://www.redblobgames.com/pathfinding/a-star/introduction.html