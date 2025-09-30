import os
import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    BasicVector,
    Box,
    ConstantVectorSource,
    Cylinder,
    DiagramBuilder,
    InverseDynamicsController,
    MeshcatVisualizer,
    MultibodyPlant,
    LeafSystem,
    Parser,
    FixedOffsetFrame,
    RevoluteJoint,
    RigidTransform,
    RotationMatrix,
    Simulator,
    Sphere,
    StartMeshcat,
    CoulombFriction,
    UnitInertia,
    SpatialInertia,
)


class PathFollowingController(LeafSystem):
    """
    A simple path-following controller for a differential-drive robot.
    - Input: State of the MultibodyPlant.
    - Output: Torques for the wheel actuators.
    """

    def __init__(self, plant, path, wheel_base, wheel_radius):
        LeafSystem.__init__(self)
        self._plant = plant
        self._plant_context = None  # To be initialized lazily.
        self.path = path
        self.wheel_base = wheel_base
        self.wheel_radius = wheel_radius

        # PID gains for heading control
        self.kp_h = 2.0
        self.ki_h = 0.0
        self.kd_h = 0.1

        # PID gains for velocity control (to generate torque)
        self.kp_v = 0.5
        self.ki_v = 0.1
        self.kd_v = 0.05

        # Target speed along the path
        self.target_speed = 0.5  # m/s

        # Declare input port for the plant's state
        self.state_input_port = self.DeclareVectorInputPort(
            "plant_state", 17
        )

        # Declare output port for the torques
        self.torque_output_port = self.DeclareVectorOutputPort(
            "wheel_torques", 2, self.CalcOutputTorques
        )

        # Store internal state for PID controllers (error integrals and previous errors)
        # [heading_integral, heading_prev_error, left_vel_integral, left_vel_prev_error, right_vel_integral, right_vel_prev_error]
        self.DeclareDiscreteState(6)

    def CalcOutputTorques(self, context, output):
        # --- 1. Get Robot State ---
        # Lazy initialization of the plant context.
        if self._plant_context is None:
            self._plant_context = self._plant.CreateDefaultContext()

        plant_state = self.state_input_port.Eval(context)
        self._plant.SetPositionsAndVelocities(self._plant_context, plant_state)
        
        chassis_body = self._plant.GetBodyByName("chassis")
        X_WC = self._plant.EvalBodyPoseInWorld(self._plant_context, chassis_body)
        robot_pos = X_WC.translation()[:2]
        robot_yaw = RotationMatrix(X_WC.rotation()).ToRollPitchYaw().yaw_angle()

        # --- 2. Find Path Error ---
        # Find the closest point on the path
        distances = np.linalg.norm(self.path - robot_pos, axis=1)
        closest_idx = np.argmin(distances)

        # Determine target point (lookahead)
        target_idx = min(closest_idx + 5, len(self.path) - 1)
        target_point = self.path[target_idx]

        # Calculate heading error
        path_heading = np.arctan2(target_point[1] - robot_pos[1], target_point[0] - robot_pos[0])
        heading_error = path_heading - robot_yaw
        # Normalize angle to [-pi, pi]
        heading_error = (heading_error + np.pi) % (2 * np.pi) - np.pi

        # --- 3. Calculate Control Commands (PID for heading) ---
        dt = 0.01 # Assuming a fixed time step for simplicity
        discrete_state = context.get_mutable_discrete_state_vector()
        heading_integral = discrete_state[0]
        heading_prev_error = discrete_state[1]

        heading_integral += heading_error * dt
        heading_derivative = (heading_error - heading_prev_error) / dt
        
        # Desired angular velocity
        omega = self.kp_h * heading_error + self.ki_h * heading_integral + self.kd_h * heading_derivative

        # Update discrete state for next iteration
        discrete_state[0] = heading_integral
        discrete_state[1] = heading_error

        # --- 4. Convert to Wheel Velocities ---
        v = self.target_speed
        v_left = v - (omega * self.wheel_base / 2)
        v_right = v + (omega * self.wheel_base / 2)

        # --- 5. Convert to Wheel Torques (PID controller on velocity) ---
        # We need wheel angular velocities: v = r * w => w = v / r
        w_left_desired = v_left / self.wheel_radius
        w_right_desired = v_right / self.wheel_radius

        # Get current wheel angular velocities from state
        left_joint = self._plant.GetJointByName("left_wheel_joint")
        right_joint = self._plant.GetJointByName("right_wheel_joint")
        w_left_current = left_joint.get_angular_rate(self._plant_context)
        w_right_current = right_joint.get_angular_rate(self._plant_context)
        
        # Get PID state variables from discrete state
        left_vel_integral = discrete_state[2]
        left_vel_prev_error = discrete_state[3]
        right_vel_integral = discrete_state[4]
        right_vel_prev_error = discrete_state[5]

        # Calculate errors
        error_left = w_left_desired - w_left_current
        error_right = w_right_desired - w_right_current

        # Update integrals
        left_vel_integral += error_left * dt
        right_vel_integral += error_right * dt

        # Calculate derivatives
        derivative_left = (error_left - left_vel_prev_error) / dt
        derivative_right = (error_right - right_vel_prev_error) / dt

        # PID control for torque
        torque_left = self.kp_v * error_left + self.ki_v * left_vel_integral + self.kd_v * derivative_left
        torque_right = self.kp_v * error_right + self.ki_v * right_vel_integral + self.kd_v * derivative_right

        # Update discrete state for next iteration
        # Drake's BasicVector does not support slice assignment directly.
        # We must get a mutable numpy view of the data to perform a slice update.
        state_values = discrete_state.get_mutable_value()
        state_values[2:6] = [left_vel_integral, error_left, right_vel_integral, error_right]

        output.SetFromVector([torque_left, torque_right])


class DrakeSimulation:
    """
    A class to set up and run a basic Drake multibody simulation.
    """

    def __init__(self, width=15, height=15):
        self.width = width
        self.height = height

        # Number of obstacles
        self.num_obstacles = 10

        # Start the Meshcat visualizer
        self.meshcat = StartMeshcat()

        # Set up the simulation diagram
        self.builder = DiagramBuilder()
        self.plant, self.scene_graph = AddMultibodyPlantSceneGraph(
            self.builder, time_step=0.001
        )

        # 1. Add all physical components to the plant
        self._add_ground()
        for i in range(self.num_obstacles):
            self._add_obstacle(i)
        self._add_diff_drive_robot()

        # 2. Finalize the plant. This is a crucial step.
        self.plant.Finalize()

        # 3. Add systems that depend on the finalized plant (like the controller).
        self._setup_control()

        # 4. Add the visualizer and build the final diagram.
        MeshcatVisualizer.AddToBuilder(self.builder, self.scene_graph, self.meshcat)

        self.diagram = self.builder.Build()

    def _add_ground(self):
        """Adds a flat ground plane to the simulation."""
        ground_friction = CoulombFriction(static_friction=1.0, dynamic_friction=0.8)
        self.plant.RegisterCollisionGeometry(
            self.plant.world_body(),
            RigidTransform(),
            Box(self.width * 2, self.height * 2, 0.1),
            "ground_collision",
            ground_friction,
        )
        self.plant.RegisterVisualGeometry(
            self.plant.world_body(),
            RigidTransform(p=[0, 0, -0.05]), # Shift down to align top with z=0
            Box(self.width * 2, self.height * 2, 0.1),
            "ground_visual",
            [0.5, 0.5, 0.5, 1.0],  # Gray color
        )

    def _add_obstacle(self, i):
        """Adds a static cylindrical obstacle to the simulation."""
        obstacle_radius = 0.5
        obstacle_height = 1.0
        obstacle_body = self.plant.AddRigidBody(
            f"obstacle_{i}",
            # Use positional arguments: (mass, radius, length, unit_vector)
            SpatialInertia.SolidCylinderWithMass(1000.0, obstacle_radius, obstacle_height, [0, 0, 1]),
        )
        self.plant.RegisterVisualGeometry(
            obstacle_body,
            RigidTransform(),
            Cylinder(obstacle_radius, obstacle_height),
            "obstacle_visual",
            [0.9, 0.1, 0.1, 1.0],  # Red color
        )
        self.plant.RegisterCollisionGeometry(
            obstacle_body,
            RigidTransform(),
            Cylinder(obstacle_radius, obstacle_height),
            "obstacle_collision",
            CoulombFriction(1.0, 0.8),
        )

        pos = np.random.uniform([-self.width*0.75, -self.height*0.75, obstacle_height / 2],[self.width*0.75, self.height*0.75, obstacle_height / 2])

        # Weld the obstacle to the world so it doesn't move
        self.plant.WeldFrames(
            self.plant.world_frame(),
            obstacle_body.body_frame(),
            RigidTransform(p=pos),
            #RigidTransform(p=[5, 5, obstacle_height / 2]),
        )

    def _add_diff_drive_robot(self):
        """Adds a differential drive robot model to the simulation."""
        chassis_mass = 5.0
        wheel_mass = 0.5
        chassis_dims = [0.3, 0.3, 0.1]  # length, width, height
        wheel_radius = 0.1
        wheel_width = 0.05

        # --- Chassis ---
        # Use positional arguments: (mass, lx, ly, lz)
        chassis_inertia = SpatialInertia.SolidBoxWithMass(chassis_mass, chassis_dims[0], chassis_dims[1], chassis_dims[2])
        self.chassis = self.plant.AddRigidBody("chassis", chassis_inertia)
        self.plant.RegisterVisualGeometry(
            self.chassis, RigidTransform(), Box(*chassis_dims), "chassis_visual", [0.1, 0.3, 0.9, 1.0] # Blue
        )
        self.plant.RegisterCollisionGeometry(
            self.chassis, RigidTransform(), Box(*chassis_dims), "chassis_collision", CoulombFriction(1.0, 0.8)
        )

        # --- Wheels ---
        # Use positional arguments: (mass, radius, length, unit_vector)
        # The wheel's axis of revolution is the y-axis.
        wheel_inertia = SpatialInertia.SolidCylinderWithMass(wheel_mass, wheel_radius, wheel_width, [0, 1, 0])

        # To orient the wheel geometry, we compose rotations.
        X_WC = RotationMatrix.MakeXRotation(np.pi / 2)

        # Left Wheel
        left_wheel = self.plant.AddRigidBody("left_wheel", wheel_inertia)
        self.plant.RegisterVisualGeometry(left_wheel, RigidTransform(X_WC), Cylinder(wheel_radius, wheel_width), "lw_viz", [0.1, 0.1, 0.1, 1.0])
        self.plant.RegisterCollisionGeometry(left_wheel, RigidTransform(X_WC), Cylinder(wheel_radius, wheel_width), "lw_col", CoulombFriction(1.0, 0.8))

        # Right Wheel
        right_wheel = self.plant.AddRigidBody("right_wheel", wheel_inertia)
        self.plant.RegisterVisualGeometry(right_wheel, RigidTransform(X_WC), Cylinder(wheel_radius, wheel_width), "rw_viz", [0.1, 0.1, 0.1, 1.0])
        self.plant.RegisterCollisionGeometry(right_wheel, RigidTransform(X_WC), Cylinder(wheel_radius, wheel_width), "rw_col", CoulombFriction(1.0, 0.8))

        # --- Joints ---
        wheel_axle_y = (chassis_dims[1] / 2 + wheel_width / 2)
        
        # Define the pose of the joint frames relative to their parent bodies' frames.
        X_PJ_left = RigidTransform(p=[0, wheel_axle_y, 0])
        X_PJ_right = RigidTransform(p=[0, -wheel_axle_y, 0])

        # Create new frames for the joints that are fixed to the chassis.
        left_joint_frame = self.plant.AddFrame(
            FixedOffsetFrame("left_wheel_joint_frame", self.chassis.body_frame(), X_PJ_left)
        )
        right_joint_frame = self.plant.AddFrame(
            FixedOffsetFrame("right_wheel_joint_frame", self.chassis.body_frame(), X_PJ_right)
        )

        # Add the revolute joints connecting the new chassis frames to the wheel frames.
        # The axis of rotation is the y-axis in the new joint frames.
        left_joint = self.plant.AddJoint(
            RevoluteJoint("left_wheel_joint", left_joint_frame, left_wheel.body_frame(), [0, 1, 0]))
        right_joint = self.plant.AddJoint(
            RevoluteJoint("right_wheel_joint", right_joint_frame, right_wheel.body_frame(), [0, 1, 0]))

        # Add actuators to the wheel joints
        self.plant.AddJointActuator("left_actuator", left_joint)
        self.plant.AddJointActuator("right_actuator", right_joint)

        self.wheel_base = wheel_axle_y * 2
        self.wheel_radius = wheel_radius

    def _setup_control(self):
        """Adds the path-following controller to the diagram."""
        # Create a simple path (e.g., a line)
        path_x = np.linspace(2, self.width - 2, 100)
        path_y = 2 + 0.5 * path_x # A sloped line
        # path_y = 5 + 3 * np.sin(path_x / 2) # A sinusoidal path
        path = np.vstack([path_x, path_y]).T

        # Create the controller system
        controller = self.builder.AddSystem(
            PathFollowingController(self.plant, path, self.wheel_base, self.wheel_radius)
        )

        # Connect the plant's state output to the controller's input
        self.builder.Connect(
            self.plant.get_state_output_port(),
            controller.get_input_port(0)
        )
        # Connect the controller's torque output to the plant's actuation input
        self.builder.Connect(
            controller.get_output_port(0),
            self.plant.get_actuation_input_port(),
        )

    def run(self, duration=10.0):
        """Runs the simulation for a given duration."""
        simulator = Simulator(self.diagram)

        # Set the initial pose of the robot
        context = simulator.get_mutable_context()
        plant_context = self.plant.GetMyContextFromRoot(context)
        initial_pose = RigidTransform(p=[2, 2, 0.15]) # Slightly raised initial height
        self.plant.SetFreeBodyPose(plant_context, self.plant.GetBodyByName("chassis"), initial_pose)

        # Publish the initial state to the visualizer
        self.diagram.ForcedPublish(context)

        # Run the simulation
        simulator.AdvanceTo(duration)


if __name__ == "__main__":
    print("Starting Drake simulation...")
    print("A Meshcat window should open in your browser.")
    # This block is now just for testing the DrakeSimulation class directly.
    # The main entry point is now main.py.
    sim = DrakeSimulation()
    sim.run(duration=20.0)