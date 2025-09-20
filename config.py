"""配置文件"""

# 模型参数
RESIZE_HEIGHT = 52
RESIZE_WIDTH = 52

# 模型文件路径
SIAMESE_WEIGHT_PATH = "./best.h5"
YOLO_WEIGHT_PATH = "./yolov3-tiny_17000.weights"
YOLO_CFG_PATH = "./yolov3-tiny.cfg"

# 服务配置
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8659
DEBUG_MODE = False
    