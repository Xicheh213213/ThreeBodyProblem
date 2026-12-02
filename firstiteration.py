import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ThreeBodyProblem:
    def __init__(self, root):
        self.root = root
        self.root.title("Модель задачи трёх тел")
        self.root.geometry("1100x750")
        self.root.resizable(True, True)

        # Гравитационная постоянная (можно масштабировать)
        self.G = 1.0

        self.create_widgets()
        self.set_default_values()  # Классическая фигура-восьмёрка

    def create_widgets(self):
        # --- Левая панель: параметры ---
        left_frame = ttk.Frame(self.root, padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(left_frame, text="Параметры тел", font=("Arial", 12, "bold")).pack(pady=(0, 10))

        self.entries = {}
        bodies = ["Тело 1", "Тело 2", "Тело 3"]
        params = ["Масса m", "x0", "y0", "vx0", "vy0"]

        for i, body in enumerate(bodies):
            frame = ttk.LabelFrame(left_frame, text=body, padding=5)
            frame.pack(fill=tk.X, pady=5)

            for j, param in enumerate(params):
                row = ttk.Frame(frame)
                row.pack(fill=tk.X, pady=2)
                ttk.Label(row, text=param, width=8).pack(side=tk.LEFT)
                entry = ttk.Entry(row, width=12)
                entry.pack(side=tk.LEFT, padx=5)
                self.entries[f"{i}_{param}"] = entry

        # Параметры интегрирования
        time_frame = ttk.LabelFrame(left_frame, text="Интегрирование", padding=5)
        time_frame.pack(fill=tk.X, pady=10)

        ttk.Label(time_frame, text="Время T:").pack(side=tk.LEFT)
        self.t_end_entry = ttk.Entry(time_frame, width=10)
        self.t_end_entry.pack(side=tk.LEFT, padx=5)
        self.t_end_entry.insert(0, "20")

        ttk.Label(time_frame, text="Точек:").pack(side=tk.LEFT, padx=(10, 0))
        self.n_points_entry = ttk.Entry(time_frame, width=8)
        self.n_points_entry.pack(side=tk.LEFT, padx=5)
        self.n_points_entry.insert(0, "2000")

        # Кнопки
        btn_frame = ttk.Frame(left_frame)
        btn_frame.pack(fill=tk.X, pady=15)

        ttk.Button(btn_frame, text="Рассчитать и построить", command=self.run_simulation).pack(fill=tk.X, pady=3)
        ttk.Button(btn_frame, text="Анимация", command=self.run_animation).pack(fill=tk.X, pady=3)
        ttk.Button(btn_frame, text="Сбросить (восьмёрка)", command=self.set_default_values).pack(fill=tk.X, pady=3)

        # --- Правая панель: график ---
        self.right_frame = ttk.Frame(self.root, padding=10)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(7, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.ax.set_title("Траектории задачи трёх тел")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.3)

    def set_default_values(self):
        """Классическая периодическая конфигурация «восьмёрка» (Chenciner–Montgomery)"""
        defaults = {
            # Тело 1
            "0_Масса m": "1.0",
            "0_x0": "0.97000436",
            "0_y0": "-0.24308753",
            "0_vx0": "0.466203685",
            "0_vy0": "0.43236573",
            # Тело 2
            "1_Масса m": "1.0",
            "1_x0": "-0.97000436",
            "1_y0": "0.24308753",
            "1_vx0": "0.466203685",
            "1_vy0": "0.43236573",
            # Тело 3
            "2_Масса m": "1.0",
            "2_x0": "0.0",
            "2_y0": "0.0",
            "2_vx0": "-0.93240737",
            "2_vy0": "-0.86473146",
        }
        for key, value in defaults.items():
            self.entries[key].delete(0, tk.END)
            self.entries[key].insert(0, value)

        self.t_end_entry.delete(0, tk.END)
        self.t_end_entry.insert(0, "20")
        self.n_points_entry.delete(0, tk.END)
        self.n_points_entry.insert(0, "2000")

    def get_parameters(self):
        try:
            masses = []
            positions = []
            velocities = []

            for i in range(3):
                m = float(self.entries[f"{i}_Масса m"].get())
                x = float(self.entries[f"{i}_x0"].get())
                y = float(self.entries[f"{i}_y0"].get())
                vx = float(self.entries[f"{i}_vx0"].get())
                vy = float(self.entries[f"{i}_vy0"].get())

                if m <= 0:
                    raise ValueError("Масса должна быть положительной")

                masses.append(m)
                positions.extend([x, y])
                velocities.extend([vx, vy])

            t_end = float(self.t_end_entry.get())
            n_points = int(self.n_points_entry.get())

            if t_end <= 0 or n_points < 10:
                raise ValueError("Некорректные параметры времени")

            return np.array(masses), np.array(positions + velocities), t_end, n_points

        except ValueError as e:
            messagebox.showerror("Ошибка ввода", f"Проверьте параметры:\n{e}")
            return None

    def equations(self, t, state, masses):
        """
        Система ОДУ задачи трёх тел.
        state = [x1, y1, x2, y2, x3, y3, vx1, vy1, vx2, vy2, vx3, vy3]
        """
        pos = state[:6].reshape(3, 2)   # (3, 2)
        vel = state[6:]                 # (6,)

        acc = np.zeros((3, 2))

        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                r_vec = pos[j] - pos[i]
                r = np.linalg.norm(r_vec)
                if r < 1e-8:          # защита от деления на ноль
                    continue
                acc[i] += self.G * masses[j] * r_vec / r**3

        derivatives = np.concatenate([vel, acc.ravel()])
        return derivatives

    def run_simulation(self):
        params = self.get_parameters()
        if params is None:
            return

        masses, y0, t_end, n_points = params
        t_eval = np.linspace(0, t_end, n_points)

        # Решение системы ОДУ
        sol = solve_ivp(
            fun=lambda t, y: self.equations(t, y, masses),
            t_span=(0, t_end),
            y0=y0,
            t_eval=t_eval,
            method="DOP853",          # Рунге–Кутта 8(5,3) высокого порядка
            rtol=1e-9,
            atol=1e-9
        )

        if not sol.success:
            messagebox.showerror("Ошибка", f"Интегрирование не удалось:\n{sol.message}")
            return

        self.last_sol = sol
        self.last_masses = masses
        self.plot_trajectories(sol)

    def plot_trajectories(self, sol):
        self.ax.clear()

        colors = ["#e74c3c", "#3498db", "#2ecc71"]
        labels = ["Тело 1", "Тело 2", "Тело 3"]

        for i in range(3):
            x = sol.y[2 * i]
            y = sol.y[2 * i + 1]
            self.ax.plot(x, y, color=colors[i], label=labels[i], linewidth=1.5, alpha=0.85)
            # Начальная точка
            self.ax.plot(x[0], y[0], "o", color=colors[i], markersize=8)
            # Конечная точка
            self.ax.plot(x[-1], y[-1], "s", color=colors[i], markersize=6)

        self.ax.set_title("Траектории задачи трёх тел")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.legend(loc="upper right")
        self.ax.grid(True, alpha=0.3)
        self.ax.set_aspect("equal", adjustable="datalim")
        self.canvas.draw()

    def run_animation(self):
        if not hasattr(self, "last_sol"):
            messagebox.showinfo("Информация", "Сначала выполните расчёт")
            return

        sol = self.last_sol
        n = len(sol.t)

        self.ax.clear()
        colors = ["#e74c3c", "#3498db", "#2ecc71"]
        lines = []
        points = []

        for i in range(3):
            line, = self.ax.plot([], [], color=colors[i], linewidth=1.5, alpha=0.7)
            point, = self.ax.plot([], [], "o", color=colors[i], markersize=10)
            lines.append(line)
            points.append(point)

        # Установка границ
        all_x = sol.y[[0, 2, 4]].ravel()
        all_y = sol.y[[1, 3, 5]].ravel()
        margin = 0.1 * max(np.ptp(all_x), np.ptp(all_y))
        self.ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
        self.ax.set_ylim(all_y.min() - margin, all_y.max() + margin)
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.3)
        self.ax.set_title("Анимация задачи трёх тел")

        def init():
            for line, point in zip(lines, points):
                line.set_data([], [])
                point.set_data([], [])
            return lines + points

        def update(frame):
            for i in range(3):
                x = sol.y[2 * i, :frame + 1]
                y = sol.y[2 * i + 1, :frame + 1]
                lines[i].set_data(x, y)
                points[i].set_data([x[-1]], [y[-1]])
            return lines + points

        # Уменьшаем количество кадров для плавности
        step = max(1, n // 400)
        frames = range(0, n, step)

        self.anim = FuncAnimation(
            self.fig, update, frames=frames,
            init_func=init, blit=True, interval=20, repeat=True
        )
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    app = ThreeBodyProblem(root)
    root.mainloop()