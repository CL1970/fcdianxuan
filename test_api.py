import requests
import base64
import os

def test_dianxuan_do1(image_path, api_url="http://localhost:8659/dianxuan/do1"):
    """
    测试/dianxuan/do1接口
    
    参数:
        image_path: 测试图片的路径
        api_url: 接口URL，默认为http://localhost:8659/dianxuan/do1
    """
    try:
        # 检查图片文件是否存在
        if not os.path.exists(image_path):
            print(f"错误: 图片文件不存在 - {image_path}")
            return
        
        # 读取图片并转换为Base64
        with open(image_path, "rb") as img_file:
            image_base64 = base64.b64encode(img_file.read()).decode('utf-8')
        
        # 准备请求数据
        payload = {
            "image": image_base64
        }
        
        # 发送POST请求
        print(f"向接口发送请求: {api_url}")
        response = requests.post(api_url, json=payload, timeout=60)
        
        # 检查响应状态码
        if response.status_code != 200:
            print(f"接口请求失败，状态码: {response.status_code}")
            print(f"响应内容: {response.text}")
            return
        
        # 解析JSON响应
        result = response.json()
        print(result)
            
    except Exception as e:
        print(f"测试过程中发生错误: {str(e)}")

if __name__ == "__main__":
    # 示例用法
    import sys
    
    # 从命令行参数获取图片路径，或使用默认路径
    if len(sys.argv) > 1:
        test_image_path = sys.argv[1]
    else:
        # 默认测试图片路径
        test_image_path = "./data/test1758096059.png"
        print(f"未指定测试图片，使用默认路径: {test_image_path}")
    
    # 调用测试函数
    test_dianxuan_do1(test_image_path)
    