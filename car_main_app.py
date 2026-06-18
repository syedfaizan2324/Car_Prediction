import customtkinter as ctk
import cv2
import PIL
from PIL import Image, ImageTk
import threading
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import messagebox
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Configure appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Load data
try:
    df = pd.read_csv("bmw.csv")
except FileNotFoundError:
    df = pd.DataFrame()
    messagebox.showerror("Error", "bmw.csv file not found")

class CTkVideoLabel(ctk.CTkLabel):
    """Enhanced label for smooth video playback"""
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._video_source = ""
        self._running = False
        
    def play(self, video_path):
        self._video_source = video_path
        self._running = True
        threading.Thread(target=self._video_loop, daemon=True).start()
        
    def stop(self):
        self._running = False
        
    def _video_loop(self):
        cap = cv2.VideoCapture(self._video_source)
        while self._running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
                
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = PIL.Image.fromarray(frame)
            
            # Maintain aspect ratio
            width, height = self.winfo_width(), self.winfo_height()
            if width > 0 and height > 0:
                img.thumbnail((width, height))
                img_tk = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
                self.configure(image=img_tk)
                self.image = img_tk
                
        cap.release()

class   ComparisonTool(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._setup_ui()
        
    def _setup_ui(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        # Main container with scrollbar
        self.canvas = ctk.CTkCanvas(self, bg="#2b2b2b", highlightthickness=0)
        self.scrollbar = ctk.CTkScrollbar(self, orientation="vertical", command=self.canvas.yview)
        self.scrollable_frame = ctk.CTkFrame(self.canvas, fg_color="transparent")
        
        self.scrollable_frame.bind("<Configure>", 
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
            
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        
        # Bind mouse wheel for smooth scrolling
        self.canvas.bind("<Enter>", self._bind_mousewheel)
        self.canvas.bind("<Leave>", self._unbind_mousewheel)
        
        # Initial state
        self._show_model_selection()
        
    def _bind_mousewheel(self, event):
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        
    def _unbind_mousewheel(self, event):
        self.canvas.unbind_all("<MouseWheel>")
        
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
    def _show_model_selection(self):
        """Show model selection interface"""
        self.selection_frame = ctk.CTkFrame(self.scrollable_frame)
        self.selection_frame.pack(pady=50, padx=50, fill="both", expand=True)
        
        title = ctk.CTkLabel(self.selection_frame, 
                           text="Select Models to Compare",
                           font=ctk.CTkFont(size=18, weight="bold"))
        title.pack(pady=(0, 20))
        
        # Model checkboxes in a modern grid
        self.checkboxes = []
        cols = 3
        for i, model in enumerate(sorted(df['model'].unique())):
            row, col = divmod(i, cols)
            if col == 0:
                frame = ctk.CTkFrame(self.selection_frame)
                frame.pack(fill="x", padx=5, pady=5)
                
            cb = ctk.CTkCheckBox(frame, text=model)
            cb.pack(side="left", padx=5, pady=2)
            self.checkboxes.append((model, cb))
            
        # Compare button with modern styling
        compare_btn = ctk.CTkButton(self.selection_frame,
                                  text="Compare Selected",
                                  command=self._show_comparison,
                                  height=40,
                                  fg_color="#3498db",
                                  hover_color="#2980b9")
        compare_btn.pack(pady=20)
        
    def _show_comparison(self):
        """Show comparison visualizations"""
        selected = [model for model, cb in self.checkboxes if cb.get()]
        
        if not 2 <= len(selected) <= 4:
            messagebox.showwarning("Selection Error", "Please select 2-4 models")
            return
            
        # Clear previous content
        self.selection_frame.pack_forget()
        
        # Back button
        back_btn = ctk.CTkButton(self.scrollable_frame,
                               text="← Back to Selection",
                               command=self._show_model_selection,
                               fg_color="transparent",
                               hover_color="#333333",
                               anchor="w")
        back_btn.pack(pady=10, padx=20, anchor="w")
        
        # Generate and display plots
        self._generate_comparison_plots(selected)
        
    def _generate_comparison_plots(self, models):
        """Create and display comparison visualizations"""
        plot_data = df[df['model'].isin(models)]
        
        # Configure plot style
        plt.style.use('dark_background')
        sns.set_palette("husl")
        
        # Create figure with appropriate size
        fig = plt.figure(figsize=(10, 6 * len(models)), facecolor='#2b2b2b')
        plt.subplots_adjust(hspace=0.4, wspace=0.3)
        
        # Create subplots
        axes = fig.subplots(len(models) + 1, 2)
        
        # Individual model plots
        for idx, model in enumerate(models):
            model_data = plot_data[plot_data['model'] == model]
            
            # Average specs bar plot
            avg_values = model_data[['price', 'mileage', 'tax', 'mpg', 'engineSize']].mean()
            avg_values.plot(kind='bar', ax=axes[idx, 0], 
                          title=f'{model} - Average Specs',
                          color=sns.color_palette())
            
            # Price trend line plot
            sns.lineplot(data=model_data.sort_values('year'), 
                       x='year', y='price',
                       ax=axes[idx, 1],
                       color=sns.color_palette()[0])
            axes[idx, 1].set_title(f'{model} - Price Trend')
            
        # Combined comparison plots
        # Fuel type distribution
        fuel_counts = plot_data['fuelType'].value_counts()
        axes[-1, 0].pie(fuel_counts, 
                       labels=fuel_counts.index,
                       autopct='%1.1f%%',
                       colors=sns.color_palette())
        axes[-1, 0].set_title('Fuel Type Distribution')
        
        # Price vs Mileage
        sns.scatterplot(data=plot_data,
                      x='mileage', y='price',
                      hue='model',
                      palette=sns.color_palette()[:len(models)],
                      ax=axes[-1, 1])
        axes[-1, 1].set_title('Price vs Mileage')
        axes[-1, 1].legend(facecolor='#2b2b2b')
        
        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.scrollable_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=20)

class PredictionTool(ctk.CTkFrame):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._prepare_data()
        self._setup_ui()
       
        # self.geometry("1000x800")  # Set larger initial window size
        # self.minsize(800, 600)     # Set minimum window size


    def _prepare_data(self):
        self.df = df.dropna()
        self.encoder_trans = LabelEncoder()
        self.encoder_fuel = LabelEncoder()
        self.df['transmission_enc'] = self.encoder_trans.fit_transform(self.df['transmission'])
        self.df['fuelType_enc'] = self.encoder_fuel.fit_transform(self.df['fuelType'])
        self.features = ['year', 'price', 'mileage', 'engineSize', 'transmission_enc', 'fuelType_enc']
        self.X = self.df[self.features]
        self.y = self.df['model']

        X_train, _, y_train, _ = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self.train_X_full_scaled = self.scaler.transform(self.X)

    def _setup_ui(self):
        # Add this at the beginning of your _setup_ui method
        # ctk.set_widget_scaling(1.25)  # Increase all widget sizes by 25%
        # ctk.set_window_scaling(1.25)   # Increase window scaling
        # Main container with scrollbar
        ###################################this is window size
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
########################################3
        self.canvas = ctk.CTkCanvas(self, bg="#2b2b2b", highlightthickness=0)
        self.scrollbar = ctk.CTkScrollbar(self, orientation="vertical", command=self.canvas.yview)
        self.scrollable_frame = ctk.CTkFrame(self.canvas, fg_color="transparent")
        
        self.scrollable_frame.bind("<Configure>", 
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
            
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        
        # Title
        title = ctk.CTkLabel(self.scrollable_frame, 
                           text="Car Model Prediction Tool",
                           font=ctk.CTkFont(size=18, weight="bold"))
        title.pack(pady=(20, 10))
        
        # Description
        desc = ctk.CTkLabel(self.scrollable_frame,
                          text="Enter car specifications to predict the most likely BMW models",
                          font=ctk.CTkFont(size=12))
        desc.pack(pady=(0, 20))
        
        # Input fields
        options = {
            'year': sorted(self.df['year'].unique().astype(str)),
            'price': sorted(self.df['price'].unique().astype(str)),
            'mileage': sorted(self.df['mileage'].unique().astype(str)),
            'engineSize': sorted(self.df['engineSize'].unique().astype(str)),
            'transmission': sorted(self.df['transmission'].unique()),
            'fuelType': sorted(self.df['fuelType'].unique()),
        }

        self.inputs = {}
        input_frame = ctk.CTkFrame(self.scrollable_frame)
        input_frame.pack(pady=10, padx=50, fill="x")
        
        row = 0
        for key, vals in options.items():
            label = ctk.CTkLabel(input_frame, text=f"{key.capitalize()}:", anchor="w")
            label.grid(row=row, column=0, padx=10, pady=5, sticky="w")
            combo = ctk.CTkComboBox(input_frame, values=vals)
            combo.grid(row=row, column=1, padx=10, pady=5, sticky="ew")
            self.inputs[key] = combo
            row += 1

        # Prediction button
        btn_frame = ctk.CTkFrame(self.scrollable_frame, fg_color="transparent")
        btn_frame.pack(pady=20)
        
        btn = ctk.CTkButton(btn_frame, 
                          text="🔍 Predict Car Models", 
                          command=self._predict,
                          height=40,
                          fg_color="#3498db",
                          hover_color="#2980b9")
        btn.pack(pady=10)
        
        # Results display
        self.result_frame = ctk.CTkFrame(self.scrollable_frame)
        self.result_frame.pack(pady=20, padx=50, fill="both", expand=True)
        
        self.result_title = ctk.CTkLabel(self.result_frame, 
                                      text="Top Predicted Models:",
                                      font=ctk.CTkFont(size=14, weight="bold"))
        self.result_title.pack(pady=(10, 5))
        
        self.result_label = ctk.CTkLabel(self.result_frame, text="", font=ctk.CTkFont(size=14))
        self.result_label.pack(pady=10)
        
        # Bind mouse wheel for smooth scrolling
        self.canvas.bind("<Enter>", self._bind_mousewheel)
        self.canvas.bind("<Leave>", self._unbind_mousewheel)
        
    def _bind_mousewheel(self, event):
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        
    def _unbind_mousewheel(self, event):
        self.canvas.unbind_all("<MouseWheel>")
        
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")

    def _predict(self):
        try:
            input_data = [
                int(self.inputs['year'].get()),
                float(self.inputs['price'].get()),
                float(self.inputs['mileage'].get()),
                float(self.inputs['engineSize'].get()),
                self.encoder_trans.transform([self.inputs['transmission'].get()])[0],
                self.encoder_fuel.transform([self.inputs['fuelType'].get()])[0],
            ]
            input_scaled = self.scaler.transform([input_data])
            distances = np.linalg.norm(self.train_X_full_scaled - input_scaled, axis=1)
            nearest_indices = distances.argsort()[:3]
            top_models = self.y.iloc[nearest_indices].value_counts().index.tolist()
            
            # Format results nicely
            result_text = "\n".join([f"🏆 {i+1}. {model}" for i, model in enumerate(top_models)])
            self.result_label.configure(text=result_text)
            
            # Show probability distribution visualization
            self._show_probability_distribution(top_models)

        except Exception as e:
            messagebox.showerror("Error", f"Prediction error: {e}")

    def _show_probability_distribution(self, top_models):
        # Clear previous plot if exists
        for widget in self.result_frame.winfo_children():
            if isinstance(widget, FigureCanvasTkAgg):
                widget.get_tk_widget().destroy()
        
        # Create probability distribution plot
        fig = plt.figure(figsize=(8, 4), facecolor='#2b2b2b')
        ax = fig.add_subplot(111)
        
        # Simple bar plot showing the top models
        ax.bar(top_models, [0.9, 0.7, 0.5][:len(top_models)], 
              color=sns.color_palette("husl", len(top_models)))
        
        ax.set_title('Model Probability Distribution', color='white')
        ax.set_ylabel('Probability Score', color='white')
        ax.set_facecolor('#2b2b2b')
        ax.tick_params(colors='white')
        
        for spine in ax.spines.values():
            spine.set_color('white')


        # self.result_frame.pack_propagate(False)  # Prevent size collapse
        # self.result_frame.grid_propagate(False)  


        # Embed in Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.result_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, pady=10)

class CarDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        self._setup_main_window()
        self._create_sidebar()
        self._create_content_area()
        
    def _setup_main_window(self):
        self.title("Car Analytics Dashboard")
        self.geometry("1280x720")
        self.minsize(1024, 600)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)
        
    def _create_sidebar(self):
        # Sidebar frame with enhanced styling
        sidebar = ctk.CTkFrame(self, width=240, corner_radius=0, fg_color="#1a1a1a")
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_rowconfigure(5, weight=1)
        
        # Logo with improved spacing
        logo_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        logo_frame.pack(pady=(30, 40), padx=20, fill="x")
        
        logo = ctk.CTkLabel(logo_frame, 
                          text="🚗 CAR ANALYTICS",
                          font=ctk.CTkFont(size=20, weight="bold"))
        logo.pack()
        
        # Navigation buttons with enhanced styling
        buttons = [
            ("🏠 Dashboard", "#3498db", "#2980b9", lambda: self._show_content("dashboard")),
            ("📊 Cars Comparison", "#3498db", "#2980b9", lambda: self._show_content("comparison")),
            ("🔍 Predict Car", "#3498db", "#2980b9", lambda: self._show_content("predict")),
            ("⚙️ Settings", "#3498db", "#2980b9", lambda: self._show_content("settings"))
        ]
        
        for text, color, hover_color, command in buttons:
            btn = ctk.CTkButton(sidebar,
                              text=text,
                              command=command,
                              height=42,
                              corner_radius=8,
                              fg_color=color,
                              hover_color=hover_color,
                              anchor="w",
                              font=ctk.CTkFont(size=14),
                              border_spacing=10)
            btn.pack(fill="x", padx=15, pady=6)
            
        # Spacer to push logout button to bottom
        ctk.CTkFrame(sidebar, height=20, fg_color="transparent").pack(fill="x")
        
        # Enhanced red logout button
        logout_btn = ctk.CTkButton(sidebar,
                                 text="🔒 Logout",
                                 command=self._logout,
                                 height=42,
                                 corner_radius=8,
                                 fg_color="#e74c3c",
                                 hover_color="#c0392b",
                                 text_color=("white", "white"),
                                 font=ctk.CTkFont(size=14, weight="bold"),
                                 border_width=0)
        logout_btn.pack(side="bottom", pady=(0, 25), padx=15, fill="x")
        
    def _logout(self):
        messagebox.showinfo("Logout", "You have been logged out")
        
    def _create_content_area(self):
        # Main content frame - no extra padding/margins for video
        self.content = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew")
        
        # Default video content - no padding/margins
        self.video_label = CTkVideoLabel(self.content, text="")
        self.video_label.pack(expand=True, fill="both")
        
        # Tools (hidden initially)
        self.comparison_tool = ComparisonTool(self.content)
        self.prediction_tool = PredictionTool(self.content)
        
        # Start video
        # self.video_label.play("car-ui-video.mp4")
        self.video_label.play("car-ui-video.mp4")
        
    def _show_content(self, content_type):
        # Hide all content
        self.video_label.pack_forget()
        self.comparison_tool.pack_forget()
        self.prediction_tool.pack_forget()
        
        if content_type == "dashboard":
            self.video_label.pack(expand=True, fill="both")
            self.video_label.play("car-ui-video.mp4")
        elif content_type == "comparison":
            self.comparison_tool.pack(expand=True, fill="both")
        elif content_type == "predict":
            self.prediction_tool.pack(expand=True, fill="both")

if __name__ == "__main__":
    app = CarDashboard()
    app.mainloop()