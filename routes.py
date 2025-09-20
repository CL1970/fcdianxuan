from flask import request, jsonify
from processors.siamese_processor import SiameseProcessor

def register_routes(app):
    """注册所有路由"""
    
    @app.route('/dianxuan/do1', methods=['POST'])
    def dianxuan_do1():
        """处理POST请求，接收Base64图片并返回处理结果"""
        try:
            # 获取请求数据
            data = request.get_json()
            
            # 检查是否包含图片数据
            if not data or 'image' not in data:
                return jsonify({
                    'success': False,
                    'error': '请求中未包含image字段'
                }), 400
            
            # 处理图片
            result = SiameseProcessor.process_image(data['image'])
            
            # 返回结果
            return jsonify({
                'success': True,
                'result': result
            })
        
        except Exception as e:
            # 捕获并返回错误信息
            return jsonify({
                'success': False,
                'error': str(e)
            }), 500
    