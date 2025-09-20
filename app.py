from flask import Flask
from routes import register_routes

# 创建Flask应用
app = Flask(__name__)

# 注册路由
register_routes(app)

if __name__ == "__main__":
    # 启动Web服务，监听8659端口
    app.run(host='0.0.0.0', port=8659, debug=False)
    