import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
import time
from functools import wraps

def timeit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        print(f"Function {func.__name__} took {end - start:.6f} seconds")
        return result
    return wrapper

@timeit
def get_apf_v(grid, robot, target_list, max_distance=5.0):
    apf = np.zeros((grid.shape[0], grid.shape[1]))
    alpha = 0.25

    rx, ry, rvx, rvy = robot
    r_speed = np.linalg.norm([rvx, rvy])
    
    # Create meshgrid of coordinates
    X, Y = np.meshgrid(np.arange(grid.shape[1]), np.arange(grid.shape[0]))

    for target in target_list:
        tx, ty, tvx, tvy = target
        t_theta = np.arctan2(tvy, tvx)
        t_vel = np.array([tvx, tvy])

        # Vector from each grid point to robot (considering grid indices)
        g_vec_x = rx - X
        g_vec_y = ry - Y
        g_vec_norm = np.sqrt(g_vec_x**2 + g_vec_y**2)

        # Avoid division by zero
        g_vec_norm = np.where(g_vec_norm == 0, 1e-6, g_vec_norm)

        # Compute g_vel at each grid point
        g_vel_x = r_speed * g_vec_x / g_vec_norm
        g_vel_y = r_speed * g_vec_y / g_vec_norm

        # Relative velocity components
        rel_vel_x = g_vel_x - tvx
        rel_vel_y = g_vel_y - tvy
        rel_speed = np.sqrt(rel_vel_x**2 + rel_vel_y**2)

        # Relative distance to target
        rel_dist_x = tx - X
        rel_dist_y = ty - Y
        rel_dist = np.sqrt(rel_dist_x**2 + rel_dist_y**2)

        buffer_dist = np.maximum(rel_dist-1, 1e-2)

        at = np.arctan2(rel_dist_y, rel_dist_x)

        rel_mult = np.exp(0.2 * rel_speed)

        dynamic_field = rel_mult * np.log(rel_dist / (5*max_distance)) / np.log(alpha) * np.maximum(0, np.sin((at - t_theta - np.pi/2)))**3

        dynamic_field = np.clip(dynamic_field, 0, 10)
        apf += dynamic_field

        static_field = np.clip(np.log((buffer_dist) / max_distance) / np.log(alpha), 0, 10)
        apf += static_field

    return apf

@timeit
def get_apf(grid, robot, target_list, max_distance=10.0):
    apf = np.zeros((grid.shape[0], grid.shape[1]))

    alpha = 0.25

    rx, ry, rvx, rvy = robot
    r_speed = np.linalg.norm([rvx, rvy])

    target_char = np.zeros((target_list.shape[0], 6))
    for i, target in enumerate(target_list):
        tx, ty, tvx, tvy = target

        t_theta = np.arctan2(tvy, tvx)
        t_vel = np.array([tvx, tvy])
        t_speed = np.linalg.norm([tvx, tvy])

        target_char[i,:] = [tx, ty, tvx, tvy, t_theta, t_speed]

        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                g_vec = np.array([rx-j, ry-i])
                g_speed = np.linalg.norm(g_vec) if np.linalg.norm(g_vec) > 0 else 1e-6
                g_vel = r_speed * g_vec / g_speed

                rel_vel = g_vel - t_vel
                rel_speed = np.linalg.norm(rel_vel)
                rel_dist = np.linalg.norm([tx - j, ty - i])
                at = np.arctan2(tx - j, ty - i)

                rel_mult = np.exp(0.1*rel_speed)
                dcpa = rel_mult * np.log(rel_dist / (5*max_distance)) / np.log(alpha) * max(0,np.sin((-at - t_theta)))**3

                apf[i,j] += min(10,max(0,dcpa))
                apf[i,j] += min(10,np.log((rel_dist) / max_distance) / np.log(alpha))

    return apf

def plot(apf, robot, target_list):    
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot the APF as heatmap
    im = ax.imshow(
        apf,
        cmap='plasma',
        extent=[0, grid.shape[1], 0, grid.shape[0]],
        origin='lower',
        interpolation='nearest'
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('APF Value')

    ax.set_title('Artificial Potential Field with Robot and Target Positions')
    ax.set_xlabel('Width (meters)')
    ax.set_ylabel('Height (meters)')

    # Plot robot position and heading arrow
    rx, ry, rvx, rvy = robot
    r_theta = np.arctan2(rvy, rvx)
    
    # Plot robot position 
    ax.plot(rx, ry, 'bo', markersize=8, label='Robot')
    
    # Plot robot heading arrow
    arrow_length = 8
    dx = np.cos(r_theta) * arrow_length
    dy = np.sin(r_theta) * arrow_length
    ax.arrow(rx, ry, dx, dy, 
            color='blue', width=0.5, head_width=2, head_length=2, 
            alpha=0.8, length_includes_head=True)

    # Plot target positions and heading arrows
    for i, target in enumerate(target_list):
        tx, ty, tvx, tvy = target
        t_theta = np.arctan2(tvy, tvx)
        
        # Plot target position 
        ax.plot(tx, ty, 'ro', markersize=8, label='Target' if i == 0 else "")
        
        # Plot target heading arrow
        arrow_length = np.linalg.norm([tvx, tvy])
        dx = np.cos(t_theta) * arrow_length
        dy = np.sin(t_theta) * arrow_length
        ax.arrow(tx, ty, dx, dy, 
                color='red', width=0.2, head_width=1, head_length=1, 
                alpha=0.8, length_includes_head=True)

    # Add legend
    ax.legend()
    
    # Add grid for better visualization
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

import plotly.graph_objects as go

def plot_3d(apf, robot, target_list):
    """
    Create a 3D surface plot of the Artificial Potential Field using Plotly
    
    Parameters:
    apf: 2D numpy array of APF values
    robot: list [x, y, vx, vy] robot position and velocity
    target_list: numpy array of targets with shape (n, 4) [x, y, vx, vy]
    """
    # Create x and y coordinates for the grid
    x = np.arange(apf.shape[1])
    y = np.arange(apf.shape[0])
    X, Y = np.meshgrid(x, y)

    # Create the surface plot
    fig = go.Figure(data=[go.Surface(
        z=apf, 
        x=X, 
        y=Y, 
        colorscale='Plasma',
        name='APF Surface'
    )])

    # Add robot position as 3D scatter point
    rx, ry, rvx, rvy = robot
    robot_z = apf[int(ry), int(rx)] + 2  # Elevate above surface
    
    fig.add_trace(go.Scatter3d(
        x=[rx], 
        y=[ry], 
        z=[robot_z], 
        mode='markers',
        marker=dict(size=8, color='blue', symbol='circle'),
        name='Robot'
    ))

    # Add robot velocity arrow
    r_theta = np.arctan2(rvy, rvx)
    arrow_length = 8
    dx = np.cos(r_theta) * arrow_length
    dy = np.sin(r_theta) * arrow_length
    
    fig.add_trace(go.Scatter3d(
        x=[rx, rx + dx],
        y=[ry, ry + dy],
        z=[robot_z, robot_z],
        mode='lines',
        line=dict(color='blue', width=6),
        name='Robot Direction'
    ))

    # Add target positions as 3D scatter points
    target_colors = ['red', 'orange', 'yellow', 'green', 'purple', 'pink']
    
    for i, target in enumerate(target_list[:6]):  # Limit to first 6 for visibility
        tx, ty, tvx, tvy = target
        target_z = apf[int(ty), int(tx)] + 1.5  # Elevate above surface
        
        color = target_colors[i % len(target_colors)]
        
        fig.add_trace(go.Scatter3d(
            x=[tx], 
            y=[ty], 
            z=[target_z], 
            mode='markers',
            marker=dict(size=6, color=color, symbol='diamond'),
            name=f'Target {i+1}' if i < 6 else None,
            showlegend=(i < 6)
        ))
        
        # Add target velocity arrows
        t_theta = np.arctan2(tvy, tvx)
        t_speed = np.linalg.norm([tvx, tvy])
        arrow_scale = min(t_speed * 2, 6)  # Scale arrow based on speed
        dx = np.cos(t_theta) * arrow_scale
        dy = np.sin(t_theta) * arrow_scale
        
        fig.add_trace(go.Scatter3d(
            x=[tx, tx + dx],
            y=[ty, ty + dy],
            z=[target_z, target_z],
            mode='lines',
            line=dict(color=color, width=3),
            showlegend=False
        ))

    # Customize layout
    fig.update_layout(
        title='3D Artificial Potential Field with Robot and Targets',
        scene=dict(
            xaxis_title='X Position',
            yaxis_title='Y Position',
            zaxis_title='APF Value',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            )
        ),
        width=800,
        height=600
    )
    
    fig.write_html("3d_plot.html")


DIM = 100

# np.random.seed(25)

grid = np.zeros((DIM, DIM))
robot = [DIM//2, DIM//2, 0, 1]
target_list = np.random.uniform([0, 0, -5, -5], [DIM, DIM, 5, 5], size=(50, 4))
# target_list = np.array([[40,80,0,-10],
#                         [60,80,0,-1],
#                         [40,40,1,3]])
grid[target_list[:,0].astype(int), target_list[:,1].astype(int)] = 1

apf_v = get_apf_v(grid, robot, target_list)
# apf = get_apf(grid, robot, target_list)

plot(apf_v, robot, target_list)
plot_3d(apf_v, robot, target_list)
