# 🧭 Obstacle Robot Game — SM11 (Known Obstacles)

## 📌 Overview
This part of the project focuses on path planning when **all obstacle positions and sizes are known in advance**.  
The robot must move from the start position to the goal while balancing:
- **Accuracy** → reaching with 0 collisions  
- **Speed** → reaching in minimum possible time  

---

## 🔹 Approach
- Modeled the workspace in **3D grid space**  
- Implemented the **A\* search algorithm** for pathfinding  
- Evaluated paths using a cost function that can prioritize accuracy or speed  

---

## ⚖️ Accuracy vs Speed
- **Accuracy Mode** → Strictly avoids obstacles, guarantees 0 collisions  
- **Speed Mode** → Chooses faster routes, may allow small risk of collisions  

---

## ▶️ How to install dependencies and to run 
```bash
pip install -r requirements.txt

python run_robot.py
