import sys
import os
import math
import serial

# Add integration folder to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(PROJECT_ROOT, 'integration'))

from hybrid_inference import calculate_optimal_trajectory

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QLabel, QDoubleSpinBox, QPushButton, 
                               QGroupBox, QFormLayout, QLineEdit)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

class CalculationThread(QThread):
    result_ready = Signal(dict)
    error_occurred = Signal(str)
    
    def __init__(self, tx, ty, tz, wx, wy):
        super().__init__()
        self.tx = tx
        self.ty = ty
        self.tz = tz
        self.wx = wx
        self.wy = wy
        
    def run(self):
        try:
            result = calculate_optimal_trajectory(self.tx, self.ty, self.tz, self.wx, self.wy)
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))

class MissionControlWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mission Control - Scientific Sounding Rocket")
        self.resize(1200, 850)
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e1e; color: white; }
            QLabel { color: #e0e0e0; font-size: 14px; }
            QLineEdit { background-color: #2d2d2d; color: white; padding: 5px; border: 1px solid #444; border-radius: 3px; font-size: 14px;}
            QDoubleSpinBox { background-color: #2d2d2d; color: white; padding: 5px; border: 1px solid #444; border-radius: 3px; font-size: 14px;}
            QPushButton { background-color: #007acc; color: white; padding: 10px; font-size: 14px; font-weight: bold; border-radius: 5px;}
            QPushButton:hover { background-color: #0098ff; }
            QPushButton:disabled { background-color: #555; color: #888; }
            QGroupBox { color: #00aaff; font-weight: bold; font-size: 16px; border: 1px solid #444; border-radius: 5px; margin-top: 10px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }
        """)
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        # Main layout is Horizontal (Left panel for controls, Right panel for 3D plot)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)
        
        # ==========================================
        # LEFT COLUMN: Controls & Outputs
        # ==========================================
        left_panel = QWidget()
        left_panel.setFixedWidth(400)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(20)
        
        # --- TITLE ---
        title_label = QLabel("🚀 TARGET ACQUISITION")
        title_label.setAlignment(Qt.AlignCenter)
        title_font = QFont("Arial", 18, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setStyleSheet("color: #00aaff;")
        left_layout.addWidget(title_label)
        
        # --- INPUT PANEL ---
        input_group = QGroupBox("Environment Variables")
        input_layout = QFormLayout(input_group)
        input_layout.setSpacing(15)
        
        self.spin_tx = self._create_spinbox(-50000, 50000, 15000.0)
        self.spin_ty = self._create_spinbox(-50000, 50000, -8000.0)
        self.spin_tz = self._create_spinbox(-5000, 5000, 250.0)
        self.spin_wx = self._create_spinbox(-50, 50, 5.0)
        self.spin_wy = self._create_spinbox(-50, 50, -3.0)
        
        input_layout.addRow("Target X (m):", self.spin_tx)
        input_layout.addRow("Target Y (m):", self.spin_ty)
        input_layout.addRow("Target Z (m):", self.spin_tz)
        input_layout.addRow("Wind X (m/s):", self.spin_wx)
        input_layout.addRow("Wind Y (m/s):", self.spin_wy)
        
        left_layout.addWidget(input_group)
        
        # --- ACTION BUTTON ---
        self.calc_btn = QPushButton("Calculate Launch Parameters")
        self.calc_btn.clicked.connect(self.start_calculation)
        left_layout.addWidget(self.calc_btn)
        
        # --- OUTPUT PANEL ---
        output_group = QGroupBox("Optimized Trajectory Solution")
        output_layout = QFormLayout(output_group)
        output_layout.setSpacing(15)
        
        self.lbl_az = QLabel("---")
        self.lbl_el = QLabel("---")
        self.lbl_error = QLabel("---")
        self.lbl_az.setStyleSheet("color: #00ff00; font-weight: bold; font-size: 16px;")
        self.lbl_el.setStyleSheet("color: #00ff00; font-weight: bold; font-size: 16px;")
        self.lbl_error.setStyleSheet("color: #ff3333; font-weight: bold; font-size: 16px;")
        
        output_layout.addRow("Optimal Azimuth:", self.lbl_az)
        output_layout.addRow("Optimal Elevation:", self.lbl_el)
        output_layout.addRow("Landing Error (m):", self.lbl_error)
        
        left_layout.addWidget(output_group)
        
        # --- HARDWARE INTEGRATION PANEL ---
        hw_group = QGroupBox("Hardware Uplink (Servo Control)")
        hw_layout = QVBoxLayout(hw_group)
        hw_layout.setSpacing(10)
        
        port_layout = QHBoxLayout()
        port_layout.addWidget(QLabel("COM Port:"))
        self.port_input = QLineEdit("COM3")
        port_layout.addWidget(self.port_input)
        
        self.hw_connect_btn = QPushButton("Connect to Hardware")
        self.hw_connect_btn.setStyleSheet("background-color: #d97700; color: white;")
        self.hw_connect_btn.clicked.connect(self.connect_hardware)
        
        self.hw_send_btn = QPushButton("Send to Launcher (Servo)")
        self.hw_send_btn.setStyleSheet("background-color: #009933; color: white;")
        self.hw_send_btn.setEnabled(False)
        self.hw_send_btn.clicked.connect(self.send_to_hardware)
        
        self.hw_status = QLabel("Status: Disconnected")
        self.hw_status.setStyleSheet("color: #ff3333;")
        
        hw_layout.addLayout(port_layout)
        hw_layout.addWidget(self.hw_connect_btn)
        hw_layout.addWidget(self.hw_send_btn)
        hw_layout.addWidget(self.hw_status)
        
        left_layout.addWidget(hw_group)
        left_layout.addStretch()
        
        main_layout.addWidget(left_panel)
        
        # ==========================================
        # RIGHT COLUMN: 3D Trajectory Visualization
        # ==========================================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        self.figure = Figure(facecolor='#1a1a1a')
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setStyleSheet("background-color: #2d2d2d; color: white;")
        
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)
        
        self.ax = self.figure.add_subplot(111, projection='3d')
        self._style_3d_axes()
        
        main_layout.addWidget(right_panel, stretch=1)
        
        # State Variables
        self.serial_conn = None
        self.current_optimal_az = None
        self.current_optimal_el = None
        
    def _style_3d_axes(self):
        self.ax.set_facecolor('#1a1a1a')
        self.ax.tick_params(colors='white')
        self.ax.xaxis.set_pane_color((0.15, 0.15, 0.15, 1.0))
        self.ax.yaxis.set_pane_color((0.15, 0.15, 0.15, 1.0))
        self.ax.zaxis.set_pane_color((0.15, 0.15, 0.15, 1.0))
        self.ax.xaxis._axinfo["grid"].update({"color": "#444444"})
        self.ax.yaxis._axinfo["grid"].update({"color": "#444444"})
        self.ax.zaxis._axinfo["grid"].update({"color": "#444444"})
        self.ax.set_xlabel('X Distance (m)', color='cyan')
        self.ax.set_ylabel('Y Distance (m)', color='cyan')
        self.ax.set_zlabel('Altitude (m)', color='cyan')

    def _create_spinbox(self, min_val, max_val, default):
        sb = QDoubleSpinBox()
        sb.setRange(min_val, max_val)
        sb.setDecimals(1)
        sb.setValue(default)
        return sb
        
    def start_calculation(self):
        self.calc_btn.setEnabled(False)
        self.calc_btn.setText("Calculating (Nelder-Mead)...")
        self.lbl_az.setText("...")
        self.lbl_el.setText("...")
        self.lbl_error.setText("...")
        
        tx = self.spin_tx.value()
        ty = self.spin_ty.value()
        tz = self.spin_tz.value()
        wx = self.spin_wx.value()
        wy = self.spin_wy.value()
        
        self.current_target = (tx, ty, tz)
        
        self.thread = CalculationThread(tx, ty, tz, wx, wy)
        self.thread.result_ready.connect(self.on_result)
        self.thread.error_occurred.connect(self.on_error)
        self.thread.start()
        
    def on_result(self, result):
        self.current_optimal_az = result['final_azimuth']
        self.current_optimal_el = result['final_elevation']
        
        self.lbl_az.setText(f"{self.current_optimal_az:.2f}°")
        self.lbl_el.setText(f"{self.current_optimal_el:.2f}°")
        self.lbl_error.setText(f"{result['error']:.3f} meters")
        
        self.calc_btn.setEnabled(True)
        self.calc_btn.setText("Calculate Launch Parameters")
        
        if self.serial_conn and self.serial_conn.is_open:
            self.hw_send_btn.setEnabled(True)
            
        self._plot_trajectory(result)
        
    def on_error(self, err_msg):
        self.lbl_az.setText("ERROR")
        self.lbl_el.setText("ERROR")
        self.lbl_error.setText(err_msg)
        self.calc_btn.setEnabled(True)
        self.calc_btn.setText("Calculate Launch Parameters")
        
    def connect_hardware(self):
        port = self.port_input.text().strip()
        try:
            if self.serial_conn and self.serial_conn.is_open:
                self.serial_conn.close()
                
            self.serial_conn = serial.Serial(port, 9600, timeout=1)
            self.hw_status.setText(f"Status: Connected to {port}")
            self.hw_status.setStyleSheet("color: #00ff00;")
            
            if self.current_optimal_az is not None:
                self.hw_send_btn.setEnabled(True)
                
        except Exception as e:
            self.hw_status.setText(f"Status: Connection Failed")
            self.hw_status.setStyleSheet("color: #ff3333;")
            self.hw_send_btn.setEnabled(False)
            print(f"[!] Hardware Error: {e}")
            
    def send_to_hardware(self):
        if not self.serial_conn or not self.serial_conn.is_open:
            return
            
        if self.current_optimal_az is None or self.current_optimal_el is None:
            return
            
        # Format payload: AZ:xxx.x,EL:yyy.y\n
        payload = f"AZ:{self.current_optimal_az:.1f},EL:{self.current_optimal_el:.1f}\n"
        try:
            self.serial_conn.write(payload.encode('utf-8'))
            self.hw_status.setText(f"Status: Sent payload -> {payload.strip()}")
            self.hw_status.setStyleSheet("color: #00aaff;")
        except Exception as e:
            self.hw_status.setText("Status: Transmit Error")
            self.hw_status.setStyleSheet("color: #ff3333;")
            print(f"[!] Transmit Error: {e}")
            
    def _plot_trajectory(self, result):
        self.ax.clear()
        self._style_3d_axes()
        self.ax.scatter([0], [0], [0], color='yellow', s=100, label='Launch Pad', marker='^')
        tx, ty, tz = self.current_target
        self.ax.scatter([tx], [ty], [tz], color='red', s=100, label='Target', marker='X')
        ix, iy, iz = result['impact_x'], result['impact_y'], result['impact_z']
        self.ax.scatter([ix], [iy], [iz], color='lime', s=50, label='Impact Point')
        x_pts, y_pts, z_pts = result['x_points'], result['y_points'], result['z_points']
        self.ax.plot(x_pts, y_pts, z_pts, color='cyan', linewidth=2, label='Flight Arc')
        
        max_range = max([
            max(x_pts) - min(x_pts),
            max(y_pts) - min(y_pts),
            max(z_pts) - min(z_pts)
        ]) / 2.0
        
        mid_x = (max(x_pts) + min(x_pts)) * 0.5
        mid_y = (max(y_pts) + min(y_pts)) * 0.5
        mid_z = (max(z_pts) + min(z_pts)) * 0.5
        
        self.ax.set_xlim(mid_x - max_range, mid_x + max_range)
        self.ax.set_ylim(mid_y - max_range, mid_y + max_range)
        self.ax.set_zlim(mid_z - max_range, mid_z + max_range)
        self.ax.legend(loc='upper right', facecolor='#2d2d2d', edgecolor='white', labelcolor='white')
        self.figure.tight_layout()
        self.canvas.draw()

    def closeEvent(self, event):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MissionControlWindow()
    window.show()
    sys.exit(app.exec())
