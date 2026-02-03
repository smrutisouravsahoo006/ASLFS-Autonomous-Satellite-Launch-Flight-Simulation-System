import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Optional, List
import pandas as pd
class TrajectoryVisualizer:
    def __init__(self, results: Dict, vehicle_name: str ="Rocket"):
        self.results = results
        self.vehicle_name = vehicle_name
        self.R_earth = 6371000  # Radius of the Earth in meters
        self.time = results['time']
        self.position = results['position']  # Expected shape: (N, 3)
        self.velocity = results['velocity']  # Expected shape: (N, 3)
        self.altitude= results['altitude']  # Expected shape: (N,)
        self.speed = results['speed']  # Expected shape: (N,)
        self._compute_derived_quantities()
    def _compute_derived_quantities(self):
        N=len(self.time)
        self.latitude=np.zeros(N)
        self.longitude=np.zeros(N)
        for i in range(N):
            r=self.position[i]
            r_mag=np.linalg.norm(r)
            self.latitude[i]=np.degrees(np.arcsin(r[2]/r_mag))
            self.longitude[i]=np.degrees(np.arctan2(r[1],r[0]))
            if 'quaternion' in self.results:
                self.euler_angles = self._quaternion_to_euler(self.results['quaternion'])
            self.flight_path_angle= np.zeros(N)
            for i in range(N):
                r=self.position[i]
                v=self.velocity[i]
                r_unit= r/np.linalg.norm(r)
                v_radial=np.dot(v,r_unit)
                v_mag=np.linalg.norm(v)
                if v_mag>0:
                    self.flight_path_angle[i]=np.degrees(np.arcsin(v_radial/v_mag))
    def _quaternion_to_euler(self, quaternions: np.ndarray) -> np.ndarray:
        N = quaternions.shape[0]
        euler = np.zeros((N, 3))  # roll, pitch, yaw
        for i in range(N):
            w, x, y, z = quaternions[i]
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x * x + y * y)
            euler[i, 0] = np.degrees(np.arctan2(sinr_cosp, cosr_cosp))  # roll
            sinp=2*(w*y - z*x)
            if abs(sinp)>=1:
                euler[i, 1]=np.degrees(np.sign(sinp)*np.pi/2)  # pitch
            else:
                euler[i, 1]=np.degrees(np.arcsin(sinp))
            siny_cosp=2*(w*z + x*y)
            cosy_cosp=1 - 2*(y*y + z*z)
            euler[i, 2]=np.degrees(np.arctan2(siny_cosp, cosy_cosp))  # yaw
        return euler
    def plot_trajectory_3d(self, show_earth: bool=True,
                           save_path: Optional[str]=None):
        fig = plt.figure(figsize=(12, 10))
        ax= fig.add_subplot(111, projection='3d')
        x= self.position[:,0]/200
        y= self.position[:,1]/200
        z= self.position[:,2]/200
        scatter= ax.scatter(x,y,z,c =self.altitude/1000, cmap='plasma',s=10,alpha=0.6)
        ax.scatter(x[0],y[0],z[0], c='green', s=100,marker='o' ,label='Launch',edgecolors='black',linewidths=2)
        ax.scatter(x[-1],y[-1],z[-1], c='red', s=100,marker='X' ,label='Landing',edgecolors='black',linewidths=2)
        if show_earth:
            u= np.linspace(0, 2 * np.pi, 100)
            v= np.linspace(0, np.pi, 100)
            r_earth_km= self.R_earth/1000
            x_earth= r_earth_km * np.outer(np.cos(u), np.sin(v))
            y_earth= r_earth_km * np.outer(np.sin(u), np.sin(v))
            z_earth= r_earth_km * np.outer(np.ones(np.size(u)), np.cos(v))

            ax.plot_surface(x_earth, y_earth, z_earth, color='b', alpha=0.3)
        ax.set_xlabel('X (km)',fontdict=12, fontweight='bold')
        ax.set_ylabel('Y (km)',fontdict=12, fontweight='bold')
        ax.set_zlabel('Z (km)',fontdict=12, fontweight='bold')
        ax.set_title(f'3D Trajectory of {self.vehicle_name}', fontdict=14, fontweight='bold')
        cbar= fig.colorbar(scatter, ax=ax, pad=0.1)
        cbar.set_label('Altitude (km)', fontdict=12, fontweight='bold')
        ax.legend(fontsize=12,loc='upper left')
        max_range= np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max()/2.0
        mid_x= (x.max()+x.min()) * 0.5
        mid_y= (y.max()+y.min()) * 0.5
        mid_z= (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        if save_path:
            plt.savefig(save_path, dpi=300,bbox_inches='tight')
            print(f"3D trajectory plot saved to {save_path}")
        else:
            plt.show()
    def plot_3d_trajectory_plotly(self,save_path:Optional[str]=None):
        x= self.position[:,0]/200
        y= self.position[:,1]/200
        z= self.position[:,2]/200
        fig= go.Figure()
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode='lines+markers',
            marker=dict(
                size=3,
                color=self.altitude/1000,
                colorscale='Plasma',
                colorbar=dict(title="Altitude (km)"),
                showscale=True
            ),
            line=dict(color='rgba(100,100,100,0.3)', width=2),
            name='Trajectory',
            hovertemplate='<b>Position </b><br>'+'X: %{x:.1f} km<br>' +
                         'Y: %{y:.1f} km<br>' +
                         'Z: %{z:.1f} km<br>' +
                         '<extra></extra>'
            ))
        fig.add_trace(go.Scatter3d(
            x=[x[0]], y=[y[0]], z=[z[0]],
            mode='markers',
            marker=dict(size=15, color='green', symbol='circle'),
            name='Launch'
        ))
        
        # End point
        fig.add_trace(go.Scatter3d(
            x=[x[-1]], y=[y[-1]], z=[z[-1]],
            mode='markers',
            marker=dict(size=15, color='red', symbol='diamond'),
            name='End'
        ))
        
        # Earth sphere
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        r_earth_km = self.R_earth / 1000
        
        x_earth = r_earth_km * np.outer(np.cos(u), np.sin(v))
        y_earth = r_earth_km * np.outer(np.sin(u), np.sin(v))
        z_earth = r_earth_km * np.outer(np.ones(np.size(u)), np.cos(v))
        
        fig.add_trace(go.Surface(
            x=x_earth, y=y_earth, z=z_earth,
            colorscale='Blues',
            showscale=False,
            opacity=0.3,
            name='Earth'
        ))
        
        # Layout
        fig.update_layout(
            title=f'{self.vehicle_name} - 3D Trajectory',
            scene=dict(
                xaxis_title='X (km)',
                yaxis_title='Y (km)',
                zaxis_title='Z (km)',
                aspectmode='data'
            ),
            height=800,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            print(f"Interactive 3D plot saved to {save_path}")
        else:
            fig.show()
    def plot_telemetry_dashboard(self, save_path:Optional[str]=None):
        fig, axes=plt.subplots(3,3,figsize=(18,15))
        fig.suptitle(f'{self.vehicle_name} Telemetry Dashboard', fontsize=16, fontweight='bold')
        ax = axes[0, 0]
        ax.plot(self.time, self.altitude/1000, 'b-', linewidth=2)
        ax.set_xlabel('Time (s)', fontweight='bold')
        ax.set_ylabel('Altitude (km)', fontweight='bold')
        ax.set_title('Altitude Profile')
        ax.grid(True, alpha=0.3)
        
        # 2. Velocity vs Time
        ax = axes[0, 1]
        ax.plot(self.time, self.speed, 'r-', linewidth=2)
        ax.set_xlabel('Time (s)', fontweight='bold')
        ax.set_ylabel('Speed (m/s)', fontweight='bold')
        ax.set_title('Velocity Magnitude')
        ax.grid(True, alpha=0.3)
        # 3. Dynamic Pressure vs Time
        ax = axes[0, 2]
        if 'dynamic_pressure' in self.results:
            ax.plot(self.time, self.results['dynamic_pressure']/1000, 'g-', linewidth=2)
            ax.axhline(y=35, color='orange', linestyle='--', label='Max-Q Warning')
            ax.set_xlabel('Time (s)', fontweight='bold')
            ax.set_ylabel('Q (kPa)', fontweight='bold')
            ax.set_title('Dynamic Pressure')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 4. Velocity Components
        ax = axes[1, 0]
        ax.plot(self.time, self.velocity[:, 0], label='Vx', linewidth=2)
        ax.plot(self.time, self.velocity[:, 1], label='Vy', linewidth=2)
        ax.plot(self.time, self.velocity[:, 2], label='Vz', linewidth=2)
        ax.set_xlabel('Time (s)', fontweight='bold')
        ax.set_ylabel('Velocity (m/s)', fontweight='bold')
        ax.set_title('Velocity Components (ECI)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 5. Euler Angles (if available)
        ax = axes[1, 1]
        if hasattr(self, 'euler_angles'):
            ax.plot(self.time, self.euler_angles[:, 0], label='Roll', linewidth=2)
            ax.plot(self.time, self.euler_angles[:, 1], label='Pitch', linewidth=2)
            ax.plot(self.time, self.euler_angles[:, 2], label='Yaw', linewidth=2)
            ax.set_xlabel('Time (s)', fontweight='bold')
            ax.set_ylabel('Angle (°)', fontweight='bold')
            ax.set_title('Attitude (Euler Angles)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        ax = axes[1, 2]
        if 'angular_velocity' in self.results:
            omega = self.results['angular_velocity']
            ax.plot(self.time, np.degrees(omega[:, 0]), label='ωx', linewidth=2)
            ax.plot(self.time, np.degrees(omega[:, 1]), label='ωy', linewidth=2)
            ax.plot(self.time, np.degrees(omega[:, 2]), label='ωz', linewidth=2)
            ax.set_xlabel('Time (s)', fontweight='bold')
            ax.set_ylabel('Angular Rate (°/s)', fontweight='bold')
            ax.set_title('Angular Velocity (Body Frame)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 7. Ground Track
        ax = axes[2, 0]
        scatter = ax.scatter(self.longitude, self.latitude, 
                           c=self.altitude/1000, cmap='plasma', s=10)
        ax.plot(self.longitude[0], self.latitude[0], 'go', 
               markersize=12, label='Launch')
        ax.plot(self.longitude[-1], self.latitude[-1], 'r*', 
               markersize=15, label='End')
        ax.set_xlabel('Longitude (°)', fontweight='bold')
        ax.set_ylabel('Latitude (°)', fontweight='bold')
        ax.set_title('Ground Track')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label='Altitude (km)')
        
        # 8. Altitude vs Downrange
        ax = axes[2, 1]
        downrange = np.sqrt((self.position[:, 0] - self.position[0, 0])**2 + 
                           (self.position[:, 1] - self.position[0, 1])**2) / 1000
        ax.plot(downrange, self.altitude/1000, 'b-', linewidth=2)
        ax.set_xlabel('Downrange (km)', fontweight='bold')
        ax.set_ylabel('Altitude (km)', fontweight='bold')
        ax.set_title('Altitude vs Downrange')
        ax.grid(True, alpha=0.3)
        
        # 9. Flight Path Angle
        ax = axes[2, 2]
        ax.plot(self.time, self.flight_path_angle, 'purple', linewidth=2)
        ax.set_xlabel('Time (s)', fontweight='bold')
        ax.set_ylabel('γ (°)', fontweight='bold')
        ax.set_title('Flight Path Angle')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Dashboard saved to {save_path}")
        else:
            plt.show()
    def plot_phase_portrait(self, save_path:Optional[str]=None):
        if not hasattr(self, 'euler_angles') or 'angular_velocity' not in self.results:
            print("Phase portrait requires attitude and angular velocity data")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f'{self.vehicle_name} - Phase Portraits', 
                    fontsize=16, fontweight='bold')
        
        omega_deg = np.degrees(self.results['angular_velocity'])
        
        # Roll phase portrait
        axes[0].plot(self.euler_angles[:, 0], omega_deg[:, 0], 'b-', linewidth=2)
        axes[0].scatter([self.euler_angles[0, 0]], [omega_deg[0, 0]], 
                       c='green', s=100, zorder=5, label='Start')
        axes[0].scatter([self.euler_angles[-1, 0]], [omega_deg[-1, 0]], 
                       c='red', s=100, zorder=5, label='End')
        axes[0].set_xlabel('Roll Angle (°)', fontweight='bold')
        axes[0].set_ylabel('Roll Rate (°/s)', fontweight='bold')
        axes[0].set_title('Roll Phase Portrait')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Pitch phase portrait
        axes[1].plot(self.euler_angles[:, 1], omega_deg[:, 1], 'r-', linewidth=2)
        axes[1].scatter([self.euler_angles[0, 1]], [omega_deg[0, 1]], 
                       c='green', s=100, zorder=5)
        axes[1].scatter([self.euler_angles[-1, 1]], [omega_deg[-1, 1]], 
                       c='red', s=100, zorder=5)
        axes[1].set_xlabel('Pitch Angle (°)', fontweight='bold')
        axes[1].set_ylabel('Pitch Rate (°/s)', fontweight='bold')
        axes[1].set_title('Pitch Phase Portrait')
        axes[1].grid(True, alpha=0.3)
        
        # Yaw phase portrait
        axes[2].plot(self.euler_angles[:, 2], omega_deg[:, 2], 'g-', linewidth=2)
        axes[2].scatter([self.euler_angles[0, 2]], [omega_deg[0, 2]], 
                       c='green', s=100, zorder=5)
        axes[2].scatter([self.euler_angles[-1, 2]], [omega_deg[-1, 2]], 
                       c='red', s=100, zorder=5)
        axes[2].set_xlabel('Yaw Angle (°)', fontweight='bold')
        axes[2].set_ylabel('Yaw Rate (°/s)', fontweight='bold')
        axes[2].set_title('Yaw Phase Portrait')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Phase portraits saved to {save_path}")
        else:
            plt.show()
    def create_animation(self, save_path: str="trajectory_animation.gif",fps:int=30,duration:float=10.0):
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Downsample trajectory for animation
        n_frames = int(fps * duration)
        indices = np.linspace(0, len(self.time)-1, n_frames, dtype=int)
        
        x = self.position[:, 0] / 1000
        y = self.position[:, 1] / 1000
        z = self.position[:, 2] / 1000
        trajectory_line, = ax.plot([], [], [], 'b-', linewidth=2, alpha=0.6)
        current_point, = ax.plot([], [], [], 'ro', markersize=10)
        
        # Earth sphere
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        r_earth_km = self.R_earth / 1000
        x_earth = r_earth_km * np.outer(np.cos(u), np.sin(v))
        y_earth = r_earth_km * np.outer(np.sin(u), np.sin(v))
        z_earth = r_earth_km * np.outer(np.ones(np.size(u)), np.cos(v))
        
        ax.plot_surface(x_earth, y_earth, z_earth, 
                       color='lightblue', alpha=0.3, shade=True)
        
        # Set axis limits
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), 
                             z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        ax.set_xlabel('X (km)', fontweight='bold')
        ax.set_ylabel('Y (km)', fontweight='bold')
        ax.set_zlabel('Z (km)', fontweight='bold')
        
        time_text = ax.text2D(0.05, 0.95, '', transform=ax.transAxes, fontsize=14)
        alt_text = ax.text2D(0.05, 0.90, '', transform=ax.transAxes, fontsize=14)
        
        def init():
            trajectory_line.set_data([], [])
            trajectory_line.set_3d_properties([])
            current_point.set_data([], [])
            current_point.set_3d_properties([])
            time_text.set_text('')
            alt_text.set_text('')
            return trajectory_line, current_point, time_text, alt_text
        
        def animate(frame):
            idx = indices[frame]
            
            # Update trajectory up to current point
            trajectory_line.set_data(x[:idx+1], y[:idx+1])
            trajectory_line.set_3d_properties(z[:idx+1])
            
            # Update current point
            current_point.set_data([x[idx]], [y[idx]])
            current_point.set_3d_properties([z[idx]])
            
            # Update text
            time_text.set_text(f'T+{self.time[idx]:.1f}s')
            alt_text.set_text(f'Alt: {self.altitude[idx]/1000:.1f} km')
            
            return trajectory_line, current_point, time_text, alt_text
        
        anim = FuncAnimation(fig, animate, init_func=init,
                           frames=n_frames, interval=1000/fps,
                           blit=True, repeat=True)
        
        # Save animation
        writer = PillowWriter(fps=fps)
        anim.save(save_path, writer=writer)
        print(f"Animation saved to {save_path}")
        
        plt.close()


