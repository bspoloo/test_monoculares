

from classes.preditc_depth import PredictDepth

class DepthMetric3d(PredictDepth):
    def predict(self, depth, x, y):
        print(f"Predicción de profundidad: {depth[x,y]}")