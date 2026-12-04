import numpy as np 
from xarm7_lib import Robot 
from scipy.spatial.transform import Rotation , Slerp

COLOR = "green"

class Robot_Computator():
    def __init__(self): 
        self.x_arm_kinematic_params = [(0, 0, 0.267, 0), 
                                       (0, -np.pi/2, 0, 0), 
                                       (0, np.pi/2, 0.293, 0), 
                                       (0.0525, np.pi/2, 0, 0),
                                       (0.0775, np.pi/2, 0.3425, 0), 
                                       (0, np.pi/2, 0, 0), 
                                       (0.076, -np.pi/2, 0.269, 0)] 
        self.DoF = 7
        self.transform = []
        self.H_ee_tip = None
        self.H_base_tip = None
    
    def _rotation_matrix_x(self, theta):
        return np.array([[1, 0, 0, 0], 
                         [0, np.cos(theta), -np.sin(theta), 0], 
                         [0, np.sin(theta), np.cos(theta), 0], 
                         [0, 0, 0, 1]])
        
    def _rotation_matrix_z(self, theta):
        return np.array([[np.cos(theta), -np.sin(theta), 0, 0], 
                         [np.sin(theta), np.cos(theta), 0, 0], 
                         [0, 0, 1, 0], 
                         [0, 0, 0, 1]])
        
    def _translation_matrix_x(self, d): 
        return np.array([[1, 0, 0, d], 
                         [0, 1, 0, 0], 
                         [0, 0, 1, 0], 
                         [0, 0, 0, 1]])
        
    def _translation_matrix_z(self, d): 
        return np.array([[1, 0, 0, 0], 
                         [0, 1, 0, 0], 
                         [0, 0, 1, d], 
                         [0, 0, 0, 1]])
        
    def _modified_dh_params(self, a, alpha, d, theta): 
        rot_x = self._rotation_matrix_x(alpha)
        trans_x = self._translation_matrix_x(a) 
        rot_z = self._rotation_matrix_z(theta)
        trans_z = self._translation_matrix_z(d) 
        return rot_x @ trans_x @ rot_z @ trans_z 
        
    def forward_kinematics(self, configuration):
        self.transform = []
        a, alpha, d, _ = self.x_arm_kinematic_params[0]
        result = self._modified_dh_params(a, alpha, d, configuration[0]) # T_0_1 
        self.transform.append(result)
        
        for i in range(1, self.DoF): 
            a, alpha, d, _ = self.x_arm_kinematic_params[i]
            next = self._modified_dh_params(a, alpha, d, configuration[i]) # T_i_i+1 
            result = result @ next
            self.transform.append(result)
        
        return result

    def jacobian(self, configuration):
        self.forward_kinematics(configuration) 
        
        ee_pose = self.transform[-1][:3, 3]
        result = np.zeros((6, self.DoF))
        axis_local = np.array([0, 0, 1])
        
        for i in range(self.DoF):
            current_pose = self.transform[i][:3, 3]
            r_vec = ee_pose - current_pose 
            rotation = self.transform[i][:3, :3]
            
            angular_base = rotation @ axis_local
            linear_vec = np.cross(angular_base, r_vec) 
            
            result[:3, i] = linear_vec 
            result[3:, i] = angular_base
            
        return result # 6 by 7 jacobian matrix

    def inverse_kinematics(self, q_current, desired_ee_pose): 
        iterations = 10000
        learning_rate = 0.05
        tolerance = 1e-5
        
        desired_pos = desired_ee_pose[:3, 3] 
        desired_rot = desired_ee_pose[:3, :3]
        
        for _ in range(iterations): 
            current_pose = self.forward_kinematics(q_current) # 4 by 4 matrix 
            curr_pos = current_pose[:3, 3]
            curr_rot = current_pose[:3, :3]
            
            pos_error = curr_pos - desired_pos 
            rot_diff = curr_rot @ desired_rot.T
            rot_error = Rotation.from_matrix(rot_diff).as_rotvec()
            
            
            error = np.concatenate((pos_error, rot_error))
            # print(np.linalg.norm(error))

            if np.linalg.norm(error) < tolerance:
                return q_current
            
            gradient = self.jacobian(q_current).T @ error
            q_current = q_current - learning_rate * gradient
        
        return q_current

    def find_plane(self, detector, color):
        # step 3 of MILESTONE 2 
        import time
        start = time.time()
        points = []
        while True:
            state = detector.query(color)
            if state is not None: 
                print("found point")
                x1, x2 = state[0], state[1]
                points.append(x1)
                points.append(x2)

            if len(points) > 1000: 
                break

            end = time.time()
            if int(end - start) > 20: # sweep 2 seconds 
                break 
        
        print("done", len(points))
        points = np.array(points)

        centroid = np.mean(points, axis=0)
        points = points - centroid 

        __, singular_values, vh = np.linalg.svd(points)
        normal = vh[-1]

        d = -np.dot(normal, centroid)

        a, b, c = normal 
        detector.draw_plane(np.array([a, b, c, d]))

        return a,b,c,d

    # returns the transform from end effector to light saber tip all in the robot base frame
    # runs the camera detection and does the rest of the math for that
    def find_ee_tip_transform(self, robot, detector, color = "green"):
        #def select_farthest_point(robot, robot_computator):
        state = detector.query(color)
        while state is None:
            state = detector.query(color)
    
        x1, x2 = state[0], state[1]

        current_q = robot.joint_values
        self.forward_kinematics(current_q)
        ee_position = self.transform[-1][:3, 3]
        ee_rotation = self.transform[-1][:3, :3]

        x1_dist = np.linalg.norm((x1 - ee_position))
        x2_dist = np.linalg.norm((x2 - ee_position))

        if x1_dist > x2_dist: 
            hilt_pos = x2
            tip_pos = x1
        else: 
            hilt_pos = x1
            tip_pos = x2 

        x, y, z = tip_pos

        hilt_to_tip = tip_pos - hilt_pos
        ls_z = hilt_to_tip / np.linalg.norm(hilt_to_tip)

        ls_ref_y = ee_rotation[:3,1]
        ls_y = ls_ref_y - (np.dot(ls_ref_y, ls_z)/(np.linalg.norm(ls_z)**2)) * ls_z
        ls_y = ls_y / np.linalg.norm(ls_y)

        ls_x = np.cross(ls_y,ls_z)

        H_base_tip = np.array([[ls_x[0], ls_y[0], ls_z[0], x], 
                             [ls_x[1], ls_y[1], ls_z[1], y],
                             [ls_x[2], ls_y[2], ls_z[2], z],
                             [0, 0, 0, 1]]) 

        H_base_ee_inv = np.linalg.inv(self.transform[-1])
        H_ee_tip = H_base_ee_inv @ H_base_tip

        return H_ee_tip, H_base_tip

    
    # this gives a ramped trajectory in 
    def ramped_trajectory(self,robot, detector, robot_computator, goal_pose, color):
        current_q = robot.joint_values
        self.forward_kinematics(current_q)
        ee_position = self.transform[-1][:3, 3]
        ee_rotation = self.transform[-1][:3, :3]

        # find tip to ee transform
        # H_ee_tip, H_base_tip = robot_computator.find_ee_tip_transform(robot, detector, color)
        H_ee_tip = robot_computator.H_ee_tip
        H_base_tip = self.transform[-1] @ H_ee_tip
        H_tip_ee = np.linalg.inv(H_ee_tip)
        
        tip_start_position = H_base_tip[:3, 3]
        tip_start_rotation = H_base_tip[:3, :3]

        goal_position = goal_pose[:3, 3]

        step_dist = 0.01
        distance = np.linalg.norm(goal_position-tip_start_position)
        print(distance)
        num_steps = int(distance / step_dist)
        num_steps = max(num_steps, 10)
        num_steps = 3
        print("num_steps:", num_steps)

        linear_traj = np.linspace(tip_start_position, goal_position, num_steps)
        # if linear_traj.shape[0] < 30:
        #     raise "trajectory to short to calculate easy trapezoidal trajectory"

        speeds = np.ones(linear_traj.shape[0])
        speeds = speeds * 0.2
        # for i in range(10):
        #     speeds[i] = i*0.1 + 0.1
        # for i in range(10):
        #     speeds[-(i+1)] = i*0.1 + 0.1

        goal_rot = goal_pose[:3, :3]
        R_start = Rotation.from_matrix(tip_start_rotation)
        R_end = Rotation.from_matrix(goal_rot)
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([R_start, R_end]))
        rotation_traj = slerp(np.linspace(0.0, 1.0, num_steps))
        rotation_traj = rotation_traj.as_matrix()

        # command the positions
        for i in range(num_steps):
            print(f"step num {i}")

            # find tip to ee transform
            # H_ee_tip, H_base_tip = robot_computator.find_ee_tip_transform(robot, detector, color)
            # H_tip_ee = np.linalg.inv(H_ee_tip)

            target_xyz = linear_traj[i]
            target_speed = speeds[i]

            desired_tip_pose = np.eye(4)
            desired_tip_pose[:3,:3] = rotation_traj[i]
            desired_tip_pose[:3,3] = linear_traj[i]

            # H_base_ee = self.transform[-1]

            R_ee_tip = H_ee_tip[:3, :3]
            R_base_tip = H_base_tip[:3, :3]
            # R_base_ee = R_base_tip @ R_ee_tip.T 
            R_base_ee = desired_tip_pose[:3,:3] @ R_ee_tip.T 

            t_ee_tip = H_ee_tip[:3, 3]
            # p_base_ee = goal_pose[:3, 3] - R_base_ee @ t_ee_tip  
            p_base_ee = desired_tip_pose[:3, 3] - R_base_ee @ t_ee_tip  
            
            desired_ee_pose = np.eye(4)
            desired_ee_pose[:3, :3] = R_base_ee
            desired_ee_pose[:3, 3] = p_base_ee

            q_current = robot.joint_values
            q = robot_computator.inverse_kinematics(q_current, desired_ee_pose)
            robot.set_joint_targets(q, speed = speeds[i])

    def project_onto_plane(self, point, normal, d):
        point = np.asarray(point, dtype=float)
        normal = np.asarray(normal, dtype=float)
        
        norm_sq = np.dot(normal, normal)
        if norm_sq == 0:
            raise ValueError("The plane normal must be nonzero.")

        return point - ((np.dot(normal, point) + d) / norm_sq) * normal

 
def main(): 
    from xarm7_lib import Robot
    from libcapstone import LightsaberDetector 

    robot_computator = Robot_Computator() 
    detector = LightsaberDetector()
    
    with Robot() as robot:
        robot.register_visualizer(detector)

        # STEP 1 OF MILESTONE 1
        def milestone_1():
            robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0]) # home pose
            q_current = robot.joint_values
            start_pose = robot_computator.forward_kinematics(q_current)[:3, 3]
            print("initial pose = ", start_pose)
            
            num_steps = 10
            dt = 1.0 / num_steps
            for i in range(3):
                for _ in range(num_steps):
                    desired_motion = np.zeros(3)
                    desired_motion[i] = 100

                    delta_x = desired_motion / num_steps
                    x_dot = delta_x / dt
                    q_current = np.asarray(robot.joint_values, dtype=float)
                    q_dot = np.linalg.pinv(robot_computator.jacobian(q_current)) @ x_dot
                    q_next = q_current + q_dot * dt
                    robot.set_joint_targets(q_next)

                q_current = robot.joint_values
                end_pose = robot_computator.forward_kinematics(q_current)[:3, 3] 
                print(f"{i}end pose = ", end_pose)
                print(f"{i}th delta = ", end_pose - start_pose)
            
            # STEP 2 OF MILESTONE 1 
            robot.grip(1.0)
            robot.free_drive()
            input("Enter to stop\n")
            robot.end_free_drive()

            saved_pose_q = np.array([0.027495, 0.226465, 0.070983, 0.349805, 0.038457, 0.141063, 0.033092])
            robot.set_joint_targets(saved_pose_q)

            num_steps = 10
            dt = 1.0 / num_steps

            for _ in range(num_steps):
                delta_x = np.array([0, 0, -35]) / num_steps
                x_dot = delta_x / dt
                q_current = np.asarray(robot.joint_values, dtype=float)
                q_dot = np.linalg.pinv(robot_computator.jacobian(q_current)) @ x_dot
                q_next = q_current + q_dot * dt
                robot.set_joint_targets(q_next)

            robot.grip(0.27, speed=0.2)

            for _ in range(num_steps):
                delta_x = np.array([0, 0, 35]) / num_steps
                x_dot = delta_x / dt
                q_current = np.asarray(robot.joint_values, dtype=float)
                q_dot = np.linalg.pinv(robot_computator.jacobian(q_current)) @ x_dot
                q_next = q_current + q_dot * dt
                robot.set_joint_targets(q_next)

            robot.stop()

        # STEP 1 of MILESTONE 2 
        def milestone_2():
            robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0]) # home pose
            robot.grip(1.0) # open the gripper
            desired_ee_pose = np.array([[0, 0, 1, 0.6], 
                                        [0, -1, 0, 0], 
                                        [1, 0, 0, 0.3], 
                                        [0, 0, 0, 1]])
            q_current = robot.joint_values
            q = robot_computator.inverse_kinematics(q_current, desired_ee_pose)
            robot.set_joint_targets(q)

            desired_ee_pose = np.array([[0, 1, 0, 0.4], 
                                        [0, 0, 1, 0.2], 
                                        [1, 0, 0, 0.25], 
                                        [0, 0, 0, 1]])
            q_current = robot.joint_values
            q = robot_computator.inverse_kinematics(q_current, desired_ee_pose)
            robot.set_joint_targets(q)
            
            robot.grip(1.0)
            robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0])

            saved_pose_q = np.array([2.34500e-03, 3.54066e-01, 9.83950e-02, 3.34839e-01, 2.88000e-04, 5.16220e-02, 8.15370e-02])
            robot.set_joint_targets(saved_pose_q)
            robot.grip(0.25, speed=0.2)
            

            robot.grip(1)
            robot.set_joint_targets([0, 0, 0, 0, 0, 0, 0])

            approach_pose_q = np.array([[-0.027909,  0.423891, -0.425588,  0.714793, -0.147502,  0.30308,  -0.292931]])
            robot.set_joint_targets(approach_pose_q)

            saved_pose_q = np.array([-0.249469,  0.57446,  -0.203454,  0.837529,  0.2013, 0.319728, -0.646878])
            robot.set_joint_targets(saved_pose_q)
            robot.grip(0.25, speed=0.2)

            clear_q = np.array([[-0.248467, 0.182317, -0.285644,  0.802882, 0.189809, 0.601524, -0.687375]])
            robot.set_joint_targets(clear_q)

            

            def select_farthest_point(robot, robot_computator):
                state = detector.query("green")
                while state is None:
                    state = detector.query("green")
            
                x1, x2 = state[0], state[1]
                print(x1, x2)

                current_q = robot.joint_values
                robot_computator.forward_kinematics(current_q)
                ee_position = robot_computator.transform[-1][:3, 3]

                x1_dist = np.linalg.norm((x1 - ee_position))
                x2_dist = np.linalg.norm((x2 - ee_position))
                
                if x1_dist > x2_dist: 
                    return x1
                else: 
                    return x2 

            tip = select_farthest_point(robot, robot_computator)
            x, y, z = tip
            current_q = robot.joint_values
            robot_computator.forward_kinematics(current_q)
            
            H_base_tip = np.array([[0, 0, 1, x], 
                                [0, -1, 0, y],
                                [1, 0, 0, z],
                                [0, 0, 0, 1]]) 

            ee_rot = robot_computator.transform[-1][:3, :3]
            ee_pos = robot_computator.transform[-1][:3, 3]

            H_base_ee_inv = np.linalg.inv(robot_computator.transform[-1])
            H_ee_tip = H_base_ee_inv @ H_base_tip

            print(H_base_tip)
            
            
            
            # horizontal move
            desired_tip = np.array([[0, 1, 0, x],
                                    [0, 0, 1, y + 0.3],
                                    [1 ,0, 0, z],
                                    [0, 0, 0, 1]])
            desired_ee_pose = desired_tip @ np.linalg.inv(H_ee_tip)

            current_q = robot.joint_values
            desired_q = robot_computator.inverse_kinematics(current_q, desired_ee_pose)
            desired_pose = robot_computator.forward_kinematics(desired_q)
            
            robot.set_joint_targets(desired_q)

            # vertical move
            desired_tip = np.array([[1, 0, 0, x - 0.5],
                                    [0, 1, 0, y + 0.3],
                                    [0 ,0, 1, z + 0.5],
                                    [0, 0, 0, 1]])

            desired_ee_pose = desired_tip @ np.linalg.inv(H_ee_tip)

            current_q = robot.joint_values
            desired_q = robot_computator.inverse_kinematics(current_q, desired_ee_pose)
            desired_pose = robot_computator.forward_kinematics(desired_q)
            
            robot.set_joint_targets(desired_q)

        #ee_to_tip, base_to_tip= robot_computator.find_ee_tip_transform(robot, detector, color = "red")
        # robot_computator.ramped_trajectory(robot, robot_computator, home_pose)

        # robot.grip(0.25)
        # exit(0)
        """
        robot.free_drive()
        input("Enter to stop\n")
        robot.end_free_drive()


        # a,b,c,d = find_plane("red")
        # print(a, b, c, d)
        a, b, c, d = -0.3933475117937269, -0.9080137274796453, 0.14418323645349432, 0.3220964390569876
        safe_point = np.array([0.38951388, -0.00207761, 0.1317713]) 
        normal = np.array([a, b, c])
        
        plane_ctr_pt = robot_computator.project_onto_plane(safe_point, normal, d)
        
        vec_on_plane = np.array([-b, a, 0])
        vec_on_plane = vec_on_plane / np.linalg.norm(vec_on_plane)
        v1 = vec_on_plane * 0.015
        v2 = vec_on_plane * (-0.015)
        
        p1 = plane_ctr_pt + v1 
        p2 = plane_ctr_pt + v2 
        
        current_pose = robot_computator.forward_kinematics(robot.joint_values)
        current_rot = current_pose[:3, :3]
        p1_pose = np.eye(4)
        p1_pose[:3, :3] = current_rot
        p1_pose[:3, 3] = p1 

        p1_q = robot_computator.inverse_kinematics(robot.joint_values, p1_pose)
        # robot.set_joint_targets(p1_q)

        p2_pose = np.eye(4)
        p2_pose[:3, :3] = current_rot
        p2_pose[:3, 3] = p2 

        p2_q = robot_computator.inverse_kinematics(robot.joint_values, p2_pose)
        # robot.set_joint_targets(p2_q)

        H_ee_tip, H_base_tip = robot_computator.find_ee_tip_transform(robot, detector, COLOR)
        robot_computator.H_ee_tip = H_ee_tip

        # needed for pose rotation to match current light saber rotation
        p1_pose[:3,:3] = H_base_tip[:3,:3]
        p2_pose[:3,:3] = H_base_tip[:3,:3]

        # move between two points on the planen
        # print("p1")
        # # robot_computator.ramped_trajectory(robot, detector, robot_computator, p1_pose, "red")

        # H_ee_tip, H_base_tip = robot_computator.find_ee_tip_transform(robot, detector, "red")
        # robot_computator.H_ee_tip = H_ee_tip
        # robot_computator.H_base_tip = H_base_tip

        # print("after p1")
        # robot_computator.ramped_trajectory(robot, detector, robot_computator, p2_pose, "red")
        # print("after p2")

        # Re-orient with SLERP 
        #keep rotating back and forth
        while True:
            
            p1_pose[0, 3] += 0.15
            p3_pose = p1_pose.copy()
            p3_pose[:3,:3] = np.array([[0, 0, 1],
                                       [0, -1, 0],
                                       [1, 0, 0]])        


            robot_computator.ramped_trajectory(robot, detector, robot_computator, p1_pose, COLOR)
            print("after p1")

            robot_computator.ramped_trajectory(robot, detector, robot_computator, p3_pose, COLOR)
            print("after rotation")

            break
        
        # stab (back and forth)
        transform_by_z = np.array([[1, 0, 0, 0],
                                   [0, 1, 0, 0], 
                                   [0, 0, 1, 0.05],
                                   [0, 0, 0, 1]])
        p4_pose = p3_pose @ transform_by_z

        print(p3_pose)
        print(p4_pose)
        print("moving to p3 pose!")
        # robot_computator.ramped_trajectory(robot, detector, robot_computator, p4_pose, COLOR)
        robot_computator.ramped_trajectory(robot, detector, robot_computator, p3_pose, COLOR)

        # parry 
        def two_pts_average(robot, robot_computator):
            state = detector.query("red")
            while state is None:
                state = detector.query("red")
        
            x1, x2 = state[0], state[1]
            average = (x1 + x2) / 2
            return average
        
        input("Enter to continue")
        avg_pts = two_pts_average(robot, robot_computator)
        
        mid_to_tip = np.array([[1, 0, 0, 0],
                               [0, 1, 0, 0],
                               [0, 0, 1, 0.1],
                               [0, 0, 0, 1]])
        avg_H = np.eye(4)
        avg_H[:3, :3] = p3_pose[:3, :3]
        avg_H[:3, 3] = avg_pts
        parry_pose = avg_H @ mid_to_tip
        print("moving to parry_pose!")
        robot_computator.ramped_trajectory(robot, detector, robot_computator, parry_pose, COLOR)
        """

        # flourish 
        # while True:
        #     robot.free_drive()
        #     input("Enter to stop\n")
        #     robot.end_free_drive()

        #     print(robot.joint_values)

        star_qs =[[ 3.420695,  0.092704, -3.467123,  0.461061, -0.102873,  0.507527, -0.217582],
                  [ 3.418768,  0.411513, -3.543923,  0.396854, -0.10307,  -0.016176,  0.026743],
                  [ 3.418699, -0.258737, -3.580434,  0.571845, -0.103049,  0.152892,  0.269965],
                  [ 3.423519,  0.040338, -3.306879,  0.548373, -0.285328, -0.156949, -0.238315],
                  [ 3.416309,  0.040336, -3.733078,  0.5463,   -0.28351,  -0.156932,  0.682476], 
                  [ 3.420695,  0.092704, -3.467123,  0.461061, -0.102873,  0.507527, -0.217582]]

        q_stream = np.array([star_qs[0]])
        for i in range(len(star_qs)-1):
            qs = np.linspace(star_qs[i], star_qs[i+1], 100)
            q_stream = np.concatenate((q_stream, qs))
        
        import time 
        robot.set_joint_targets(star_qs[0])
        for joint in q_stream: 
            robot.servo_joints(joint)
            time.sleep(0.01) # 100Hz

if __name__ == "__main__":
    main()

