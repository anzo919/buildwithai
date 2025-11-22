"""
Tkinter GUI Frontend for Push-Up Counter

A modern, well-presented GUI application for the webcam push-up counter.
Features menu bar, real-time video display, statistics, and configuration options.

Usage:
    python pushup_counter_gui.py
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from webcam_pushup_counter import WebcamPushupCounter


class PushupCounterGUI:
    """Modern GUI frontend for the push-up counter."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Push-Up Counter - AI Fitness Tracker")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2b2b2b')
        
        # Application state
        self.counter = None
        self.is_running = False
        self.current_frame = None
        self.update_thread = None
        
        # Settings
        self.settings = {
            'camera_id': 0,
            'model_path': 'yolov8n-pose.pt',
            'confidence': 0.5,
            'width': 1280,
            'height': 720,
            'audio_feedback': False,
            'position': 'AUTO-DETECT'
        }
        
        # Statistics
        self.stats = {
            'counter_front': 0,
            'counter_left': 0,
            'counter_right': 0,
            'fps': 0.0,
            'position': 'N/A',
            'stage': 'up',
            'form_analysis': None,
            'form_score': 0.0
        }
        
        self.setup_ui()
        
    def setup_ui(self):
        """Set up the user interface."""
        # Create menu bar
        self.create_menu_bar()
        
        # Main container
        main_frame = tk.Frame(self.root, bg='#2b2b2b')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Video display
        left_panel = tk.Frame(main_frame, bg='#1e1e1e', relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Video label
        video_label_frame = tk.LabelFrame(left_panel, text="Live Video Feed", 
                                         bg='#1e1e1e', fg='white', 
                                         font=('Arial', 12, 'bold'))
        video_label_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.video_label = tk.Label(video_label_frame, bg='#000000', 
                                    text="Click 'Start Counter' to begin", 
                                    fg='white', font=('Arial', 14))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Control buttons
        control_frame = tk.Frame(left_panel, bg='#1e1e1e')
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.start_btn = tk.Button(control_frame, text="▶ Start Counter", 
                                   command=self.start_counter,
                                   bg='#4CAF50', fg='white', 
                                   font=('Arial', 11, 'bold'),
                                   padx=20, pady=10, cursor='hand2')
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = tk.Button(control_frame, text="⏹ Stop Counter", 
                                  command=self.stop_counter,
                                  bg='#f44336', fg='white', 
                                  font=('Arial', 11, 'bold'),
                                  padx=20, pady=10, cursor='hand2',
                                  state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.reset_btn = tk.Button(control_frame, text="🔄 Reset Counters", 
                                   command=self.reset_counters,
                                   bg='#FF9800', fg='white', 
                                   font=('Arial', 11, 'bold'),
                                   padx=20, pady=10, cursor='hand2',
                                   state=tk.DISABLED)
        self.reset_btn.pack(side=tk.LEFT, padx=5)
        
        # Right panel - Statistics and settings
        right_panel = tk.Frame(main_frame, bg='#1e1e1e', width=350, 
                              relief=tk.RAISED, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(0, 0))
        right_panel.pack_propagate(False)
        
        # Statistics frame
        stats_frame = tk.LabelFrame(right_panel, text="📊 Statistics", 
                                   bg='#1e1e1e', fg='white', 
                                   font=('Arial', 12, 'bold'))
        stats_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Counter display
        counter_frame = tk.Frame(stats_frame, bg='#1e1e1e')
        counter_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(counter_frame, text="Total Reps:", bg='#1e1e1e', 
                fg='#cccccc', font=('Arial', 10)).pack(anchor=tk.W)
        self.total_reps_label = tk.Label(counter_frame, text="0", 
                                         bg='#1e1e1e', fg='#4CAF50', 
                                         font=('Arial', 24, 'bold'))
        self.total_reps_label.pack(anchor=tk.W, pady=(5, 15))
        
        # Position-specific counters
        tk.Label(counter_frame, text="By Position:", bg='#1e1e1e', 
                fg='#cccccc', font=('Arial', 10)).pack(anchor=tk.W)
        
        self.front_label = tk.Label(counter_frame, text="Front: 0", 
                                    bg='#1e1e1e', fg='white', 
                                    font=('Arial', 11))
        self.front_label.pack(anchor=tk.W, pady=2)
        
        self.left_label = tk.Label(counter_frame, text="Left: 0", 
                                   bg='#1e1e1e', fg='white', 
                                   font=('Arial', 11))
        self.left_label.pack(anchor=tk.W, pady=2)
        
        self.right_label = tk.Label(counter_frame, text="Right: 0", 
                                    bg='#1e1e1e', fg='white', 
                                    font=('Arial', 11))
        self.right_label.pack(anchor=tk.W, pady=2)
        
        # Separator
        tk.Frame(stats_frame, bg='#444444', height=1).pack(fill=tk.X, padx=10, pady=10)
        
        # Performance metrics
        perf_frame = tk.Frame(stats_frame, bg='#1e1e1e')
        perf_frame.pack(fill=tk.X, padx=10, pady=10)
        
        tk.Label(perf_frame, text="Performance:", bg='#1e1e1e', 
                fg='#cccccc', font=('Arial', 10, 'bold')).pack(anchor=tk.W)
        
        self.fps_label = tk.Label(perf_frame, text="FPS: 0.0", 
                                  bg='#1e1e1e', fg='#2196F3', 
                                  font=('Arial', 11))
        self.fps_label.pack(anchor=tk.W, pady=5)
        
        self.position_label = tk.Label(perf_frame, text="Position: N/A", 
                                      bg='#1e1e1e', fg='#FF9800', 
                                      font=('Arial', 11))
        self.position_label.pack(anchor=tk.W, pady=5)
        
        self.stage_label = tk.Label(perf_frame, text="Stage: up", 
                                    bg='#1e1e1e', fg='#9C27B0', 
                                    font=('Arial', 11))
        self.stage_label.pack(anchor=tk.W, pady=5)
        
        # Separator
        tk.Frame(stats_frame, bg='#444444', height=1).pack(fill=tk.X, padx=10, pady=10)
        
        # View selector
        view_frame = tk.LabelFrame(stats_frame, text="📹 Select View", 
                                   bg='#1e1e1e', fg='white', 
                                   font=('Arial', 10, 'bold'))
        view_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.view_var = tk.StringVar(value=self.settings['position'])
        view_buttons_frame = tk.Frame(view_frame, bg='#1e1e1e')
        view_buttons_frame.pack(pady=5)
        
        views = [('FRONT', 'FRONT'), ('LEFT', 'LEFT'), ('RIGHT', 'RIGHT'), ('AUTO', 'AUTO-DETECT')]
        for text, value in views:
            btn = tk.Radiobutton(view_buttons_frame, text=text, variable=self.view_var, 
                                value=value, bg='#1e1e1e', fg='white', 
                                selectcolor='#2b2b2b', activebackground='#1e1e1e',
                                activeforeground='white', font=('Arial', 9),
                                command=self.on_view_change)
            btn.pack(side=tk.LEFT, padx=5)
        
        # Separator
        tk.Frame(stats_frame, bg='#444444', height=1).pack(fill=tk.X, padx=10, pady=10)
        
        # Form feedback/advice panel
        advice_frame = tk.LabelFrame(stats_frame, text="💡 Form Advice", 
                                    bg='#1e1e1e', fg='white', 
                                    font=('Arial', 10, 'bold'))
        advice_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Form score display
        self.form_score_label = tk.Label(advice_frame, text="Form Score: --", 
                                        bg='#1e1e1e', fg='#4CAF50', 
                                        font=('Arial', 12, 'bold'))
        self.form_score_label.pack(pady=5)
        
        # Advice text area with scrollbar
        advice_text_frame = tk.Frame(advice_frame, bg='#1e1e1e')
        advice_text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        scrollbar = tk.Scrollbar(advice_text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.advice_text = tk.Text(advice_text_frame, height=8, width=30,
                                   bg='#2b2b2b', fg='white', 
                                   font=('Arial', 10),
                                   wrap=tk.WORD, yscrollcommand=scrollbar.set,
                                   relief=tk.FLAT, bd=0)
        self.advice_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.advice_text.yview)
        
        # Insert initial message
        self.advice_text.insert('1.0', "Start the counter to receive form feedback...")
        self.advice_text.config(state=tk.DISABLED)
        
        # Status bar
        self.status_bar = tk.Label(self.root, text="Ready", 
                                  bg='#1e1e1e', fg='#4CAF50', 
                                  font=('Arial', 10), anchor=tk.W, 
                                  relief=tk.SUNKEN, bd=1)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
    def create_menu_bar(self):
        """Create the menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Model...", command=self.load_model)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing)
        
        # Settings menu
        settings_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Settings", menu=settings_menu)
        settings_menu.add_command(label="Camera Settings...", command=self.camera_settings)
        settings_menu.add_command(label="Detection Settings...", command=self.detection_settings)
        settings_menu.add_command(label="Position Settings...", command=self.position_settings)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Show Statistics", command=self.show_statistics)
        view_menu.add_separator()
        view_menu.add_command(label="Full Screen", command=self.toggle_fullscreen)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="User Guide", command=self.show_guide)
        
    def start_counter(self):
        """Start the push-up counter."""
        if self.is_running:
            return
            
        try:
            self.status_bar.config(text="Initializing camera and model...", fg='#FF9800')
            self.root.update()
            
            # Initialize counter (skip position menu for GUI)
            self.counter = WebcamPushupCounter(
                camera_id=self.settings['camera_id'],
                model_path=self.settings['model_path'],
                conf=self.settings['confidence'],
                target_width=self.settings['width'],
                target_height=self.settings['height'],
                audio_feedback=self.settings['audio_feedback'],
                skip_position_menu=True  # Skip console menu for GUI
            )
            
            # Set position based on current view selection
            selected_view = self.view_var.get()
            if selected_view != 'AUTO-DETECT':
                self.counter.detected_position = selected_view
                self.counter.manual_position_set = True
            else:
                self.counter.manual_position_set = False
                self.counter.detected_position = None
            
            self.is_running = True
            self.start_btn.config(state=tk.DISABLED)
            self.stop_btn.config(state=tk.NORMAL)
            self.reset_btn.config(state=tk.NORMAL)
            
            # Start update thread
            self.update_thread = threading.Thread(target=self.update_video, daemon=True)
            self.update_thread.start()
            
            self.status_bar.config(text="Counter running...", fg='#4CAF50')
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start counter:\n{str(e)}")
            self.status_bar.config(text="Error starting counter", fg='#f44336')
            self.is_running = False
    
    def stop_counter(self):
        """Stop the push-up counter."""
        if not self.is_running:
            return
            
        self.is_running = False
        self.status_bar.config(text="Stopping counter...", fg='#FF9800')
        
        if self.counter:
            self.counter.cap.release()
            cv2.destroyAllWindows()
            if hasattr(self.counter, 'print_summary'):
                self.counter.print_summary()
        
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.reset_btn.config(state=tk.DISABLED)
        
        self.video_label.config(image='', text="Counter stopped. Click 'Start Counter' to begin again.")
        self.status_bar.config(text="Counter stopped", fg='#cccccc')
    
    def reset_counters(self):
        """Reset all counters."""
        if self.counter:
            self.counter.counter_left = 0
            self.counter.counter_right = 0
            self.counter.counter_front = 0
            self.counter.stage_left = 'up'
            self.counter.stage_right = 'up'
            self.counter.stage_front = 'up'
            self.status_bar.config(text="Counters reset", fg='#FF9800')
    
    def update_video(self):
        """Update video frame in a separate thread."""
        while self.is_running and self.counter:
            try:
                t_frame_start = time.time()
                ret, frame = self.counter.cap.read()
                if not ret:
                    break
                
                frame = cv2.resize(frame, (self.counter.target_width, self.counter.target_height))
                
                # Run inference
                t_infer_start = time.time()
                results = self.counter.model.predict(frame, conf=self.counter.conf, verbose=False)
                t_infer = time.time() - t_infer_start
                
                # Process results
                try:
                    keypoints = results[0].keypoints.xy[0]
                    p = keypoints.cpu().numpy()
                    frame = self.counter.process_body(frame, p)
                except (IndexError, AttributeError, RuntimeError):
                    cv2.putText(frame, "No pose detected", (20, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # Update frame times for FPS calculation
                t_frame_total = time.time() - t_frame_start
                self.counter.frame_times.append(t_frame_total)
                if len(self.counter.frame_times) > 100:
                    self.counter.frame_times.pop(0)
                self.counter.frame_count += 1
                
                # Update statistics
                if self.counter.detected_position == 'FRONT':
                    current_counter = self.counter.counter_front
                elif self.counter.detected_position == 'LEFT':
                    current_counter = self.counter.counter_left
                else:
                    current_counter = self.counter.counter_right
                
                # Calculate FPS
                if len(self.counter.frame_times) > 0:
                    avg_time = np.mean(self.counter.frame_times[-30:])
                    fps = 1.0 / avg_time if avg_time > 0 else 0
                else:
                    fps = 0
                
                # Get current stage based on position
                if self.counter.detected_position == 'LEFT':
                    current_stage = self.counter.stage_left
                elif self.counter.detected_position == 'RIGHT':
                    current_stage = self.counter.stage_right
                elif self.counter.detected_position == 'FRONT':
                    current_stage = self.counter.stage_front
                else:
                    current_stage = 'up'
                
                # Get form analysis if available
                form_analysis = self.counter.current_form_analysis
                form_score = 0.0
                if form_analysis and isinstance(form_analysis, dict):
                    form_score = form_analysis.get('overall_score', 0.0) * 100
                
                # Update stats including form analysis
                self.stats = {
                    'counter_front': self.counter.counter_front,
                    'counter_left': self.counter.counter_left,
                    'counter_right': self.counter.counter_right,
                    'fps': fps,
                    'position': self.counter.detected_position or 'N/A',
                    'stage': current_stage,
                    'form_analysis': form_analysis,
                    'form_score': form_score
                }
                
                # Convert frame for display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Resize for display (maintain aspect ratio)
                display_width = 800
                display_height = int(frame_pil.height * (display_width / frame_pil.width))
                frame_pil = frame_pil.resize((display_width, display_height), Image.Resampling.LANCZOS)
                
                frame_tk = ImageTk.PhotoImage(image=frame_pil)
                
                # Update UI in main thread
                self.root.after(0, self.update_display, frame_tk)
                
                time.sleep(0.03)  # ~30 FPS update rate
                
            except Exception as e:
                if self.is_running:
                    print(f"Error in update_video: {e}")
                break
    
    def update_display(self, frame_tk):
        """Update the display with new frame and statistics."""
        if not self.is_running:
            return
            
        self.video_label.config(image=frame_tk)
        self.video_label.image = frame_tk  # Keep a reference
        
        # Update statistics
        total = max(self.stats['counter_front'], 
                   self.stats['counter_left'], 
                   self.stats['counter_right'])
        self.total_reps_label.config(text=str(total))
        self.front_label.config(text=f"Front: {self.stats['counter_front']}")
        self.left_label.config(text=f"Left: {self.stats['counter_left']}")
        self.right_label.config(text=f"Right: {self.stats['counter_right']}")
        self.fps_label.config(text=f"FPS: {self.stats['fps']:.1f}")
        self.position_label.config(text=f"Position: {self.stats['position']}")
        self.stage_label.config(text=f"Stage: {self.stats['stage']}")
        
        # Update form advice
        form_analysis = self.stats.get('form_analysis')
        if form_analysis and isinstance(form_analysis, dict):
            form_score = self.stats.get('form_score', 0.0)
            # Color code: green (>70%), orange (50-70%), red (<50%)
            if form_score > 70:
                score_color = '#4CAF50'  # Green
            elif form_score > 50:
                score_color = '#FF9800'  # Orange
            else:
                score_color = '#f44336'  # Red
            
            self.form_score_label.config(
                text=f"Form Score: {form_score:.0f}%",
                fg=score_color
            )
            
            # Update advice text
            self.advice_text.config(state=tk.NORMAL)
            self.advice_text.delete('1.0', tk.END)
            
            feedback_messages = form_analysis.get('feedback_messages', [])
            if feedback_messages:
                # Format messages with bullet points
                advice_content = "\n\n".join([f"• {msg}" for msg in feedback_messages])
            else:
                advice_content = "Excellent form! Keep it up!"
            
            self.advice_text.insert('1.0', advice_content)
            self.advice_text.config(state=tk.DISABLED)
        else:
            self.form_score_label.config(text="Form Score: --", fg='#cccccc')
            self.advice_text.config(state=tk.NORMAL)
            self.advice_text.delete('1.0', tk.END)
            if self.is_running:
                self.advice_text.insert('1.0', "Waiting for pose detection...\n\nMake sure you're fully visible in the camera frame.")
            else:
                self.advice_text.insert('1.0', "Start the counter to receive form feedback...")
            self.advice_text.config(state=tk.DISABLED)
    
    def load_model(self):
        """Load a custom model file."""
        filename = filedialog.askopenfilename(
            title="Select YOLOv8 Model",
            filetypes=[("PyTorch Model", "*.pt"), ("All Files", "*.*")]
        )
        if filename:
            self.settings['model_path'] = filename
            self.status_bar.config(text=f"Model set to: {filename}", fg='#4CAF50')
    
    def camera_settings(self):
        """Open camera settings dialog."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Camera Settings")
        dialog.geometry("400x300")
        dialog.configure(bg='#2b2b2b')
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(dialog, text="Camera ID:", bg='#2b2b2b', fg='white', 
                font=('Arial', 10)).pack(pady=10)
        camera_var = tk.StringVar(value=str(self.settings['camera_id']))
        camera_entry = tk.Entry(dialog, textvariable=camera_var, width=20)
        camera_entry.pack(pady=5)
        
        tk.Label(dialog, text="Resolution:", bg='#2b2b2b', fg='white', 
                font=('Arial', 10)).pack(pady=10)
        
        res_frame = tk.Frame(dialog, bg='#2b2b2b')
        res_frame.pack(pady=5)
        
        width_var = tk.StringVar(value=str(self.settings['width']))
        height_var = tk.StringVar(value=str(self.settings['height']))
        
        tk.Label(res_frame, text="Width:", bg='#2b2b2b', fg='white').pack(side=tk.LEFT, padx=5)
        width_entry = tk.Entry(res_frame, textvariable=width_var, width=10)
        width_entry.pack(side=tk.LEFT, padx=5)
        
        tk.Label(res_frame, text="Height:", bg='#2b2b2b', fg='white').pack(side=tk.LEFT, padx=5)
        height_entry = tk.Entry(res_frame, textvariable=height_var, width=10)
        height_entry.pack(side=tk.LEFT, padx=5)
        
        def save_settings():
            try:
                self.settings['camera_id'] = int(camera_var.get())
                self.settings['width'] = int(width_var.get())
                self.settings['height'] = int(height_var.get())
                dialog.destroy()
                messagebox.showinfo("Settings", "Camera settings saved!")
            except ValueError:
                messagebox.showerror("Error", "Please enter valid numbers")
        
        tk.Button(dialog, text="Save", command=save_settings, 
                 bg='#4CAF50', fg='white', padx=20, pady=5).pack(pady=20)
    
    def detection_settings(self):
        """Open detection settings dialog."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Detection Settings")
        dialog.geometry("350x200")
        dialog.configure(bg='#2b2b2b')
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(dialog, text="Confidence Threshold:", bg='#2b2b2b', fg='white', 
                font=('Arial', 10)).pack(pady=10)
        
        conf_var = tk.DoubleVar(value=self.settings['confidence'])
        conf_scale = tk.Scale(dialog, from_=0.1, to=1.0, resolution=0.05, 
                             orient=tk.HORIZONTAL, variable=conf_var,
                             bg='#2b2b2b', fg='white', length=300)
        conf_scale.pack(pady=10)
        
        conf_label = tk.Label(dialog, text=f"Current: {conf_var.get():.2f}", 
                             bg='#2b2b2b', fg='white')
        conf_label.pack()
        
        def update_label(val):
            conf_label.config(text=f"Current: {float(val):.2f}")
        conf_scale.config(command=update_label)
        
        audio_var = tk.BooleanVar(value=self.settings['audio_feedback'])
        audio_check = tk.Checkbutton(dialog, text="Enable Audio Feedback", 
                                    variable=audio_var, bg='#2b2b2b', fg='white',
                                    selectcolor='#1e1e1e')
        audio_check.pack(pady=10)
        
        def save_settings():
            self.settings['confidence'] = conf_var.get()
            self.settings['audio_feedback'] = audio_var.get()
            dialog.destroy()
            messagebox.showinfo("Settings", "Detection settings saved!")
        
        tk.Button(dialog, text="Save", command=save_settings, 
                 bg='#4CAF50', fg='white', padx=20, pady=5).pack(pady=20)
    
    def on_view_change(self):
        """Handle view selection change."""
        selected_view = self.view_var.get()
        self.settings['position'] = selected_view
        
        if self.counter and self.is_running:
            if selected_view != 'AUTO-DETECT':
                self.counter.detected_position = selected_view
                self.counter.manual_position_set = True
                self.counter.position_history = []  # Reset position history
            else:
                self.counter.manual_position_set = False
                self.counter.detected_position = None
                self.counter.position_history = []
            self.status_bar.config(text=f"View changed to: {selected_view}", fg='#4CAF50')
        else:
            self.status_bar.config(text=f"View set to: {selected_view} (will apply when counter starts)", fg='#FF9800')
    
    def position_settings(self):
        """Open position settings dialog."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Position Settings")
        dialog.geometry("300x250")
        dialog.configure(bg='#2b2b2b')
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(dialog, text="Select Position:", bg='#2b2b2b', fg='white', 
                font=('Arial', 12, 'bold')).pack(pady=20)
        
        position_var = tk.StringVar(value=self.view_var.get())
        
        positions = [
            ('AUTO-DETECT', 'AUTO-DETECT'),
            ('FRONT', 'FRONT'),
            ('LEFT', 'LEFT'),
            ('RIGHT', 'RIGHT')
        ]
        
        for text, value in positions:
            tk.Radiobutton(dialog, text=text, variable=position_var, value=value,
                          bg='#2b2b2b', fg='white', selectcolor='#1e1e1e',
                          activebackground='#2b2b2b', activeforeground='white').pack(anchor=tk.W, padx=50, pady=5)
        
        def save_settings():
            self.view_var.set(position_var.get())
            self.settings['position'] = position_var.get()
            # Update counter if running
            if self.counter and self.is_running:
                self.on_view_change()
            dialog.destroy()
            messagebox.showinfo("Settings", "Position settings saved!")
        
        tk.Button(dialog, text="Save", command=save_settings, 
                 bg='#4CAF50', fg='white', padx=20, pady=5).pack(pady=20)
    
    def show_statistics(self):
        """Show detailed statistics window."""
        if not self.counter:
            messagebox.showinfo("Statistics", "Please start the counter first.")
            return
        
        stats_window = tk.Toplevel(self.root)
        stats_window.title("Detailed Statistics")
        stats_window.geometry("400x500")
        stats_window.configure(bg='#2b2b2b')
        
        tk.Label(stats_window, text="Session Statistics", bg='#2b2b2b', 
                fg='white', font=('Arial', 16, 'bold')).pack(pady=20)
        
        # Add detailed stats here
        stats_text = f"""
Duration: {time.time() - self.counter.start_time:.1f}s
Frames: {self.counter.frame_count}
Average FPS: {np.mean(self.counter.frame_times) if self.counter.frame_times else 0:.1f}

Reps:
  Front: {self.counter.counter_front}
  Left: {self.counter.counter_left}
  Right: {self.counter.counter_right}

Position: {self.counter.detected_position}
Mode: {'MANUAL' if self.counter.manual_position_set else 'AUTO-DETECT'}
        """
        
        tk.Label(stats_window, text=stats_text, bg='#2b2b2b', fg='white', 
                font=('Arial', 11), justify=tk.LEFT).pack(pady=20, padx=20)
    
    def toggle_fullscreen(self):
        """Toggle fullscreen mode."""
        self.root.attributes('-fullscreen', 
                           not self.root.attributes('-fullscreen'))
    
    def show_about(self):
        """Show about dialog."""
        messagebox.showinfo("About", 
                          "Push-Up Counter - AI Fitness Tracker\n\n"
                          "Version 1.0\n"
                          "Powered by YOLOv8 Pose Estimation\n\n"
                          "Track your push-ups with real-time form analysis!")
    
    def show_guide(self):
        """Show user guide."""
        guide_text = """
Push-Up Counter User Guide

1. Click 'Start Counter' to begin tracking
2. Select your position (FRONT, LEFT, RIGHT, or AUTO-DETECT)
3. Perform push-ups in front of the camera
4. View real-time statistics on the right panel
5. Use 'Reset Counters' to reset the count
6. Access settings via the menu bar

Tips:
- Ensure good lighting
- Keep your full body in frame
- Maintain consistent position
        """
        messagebox.showinfo("User Guide", guide_text)
    
    def on_closing(self):
        """Handle window closing."""
        if self.is_running:
            self.stop_counter()
        self.root.quit()
        self.root.destroy()


def main():
    """Main entry point."""
    root = tk.Tk()
    app = PushupCounterGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == '__main__':
    main()

