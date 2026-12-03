"""Where is the time lost? Compare the speed the rover had with the speed its best form would have had."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import os; os.chdir(ROOT)
import importlib, numpy as np, torch
import controller, esa_problem, masks
udp = esa_problem.load_udp("morphing-rovers")
off = importlib.import_module("official.morphing-rovers")
forms = np.load("results/refined_forms.npy")
x = controller.steering_chromosome(forms=forms)
for m, s in [(0, 0), (2, 3), (5, 1)]:
    rover = off.Rover(x)
    start = off.SCENARIO_POSITIONS[m][s][:2].clone(); goal = off.SCENARIO_POSITIONS[m][s][2:4]
    rover.reset(start); d0 = float((goal - start).norm())
    used, best, modes, heading_err = [], [], [], []
    for t in range(500):
        rv, mv = udp.env.extract_local_view(rover.position, rover.angle, m)
        rover.update_rover_state(rv, mv, goal - rover.position, d0)
        used.append(float(rover.mode_efficiency))
        best.append(float(masks.velocity_matrix(forms, mv.numpy()[None]).max()))
        modes.append(rover.current_mode)
        if float((goal - rover.position).norm()) <= 6: break
    used, best = np.array(used), np.array(best)
    print(f"map{m+1} sc{s+1}: steps={t}  Tmin={d0/11:.1f}  T/Tmin={t/(d0/11):.2f}  "
          f"mean 1/v used={np.mean(1/used):.2f}  mean 1/v best={np.mean(1/best):.2f}  switches={np.sum(np.diff(modes)!=0)}")
