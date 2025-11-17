from paddleocr import PPChatOCRv4Doc
import openai
import re
import json
from PIL import Image
import os
import numpy as np
from openai import OpenAI

def extract_full_text(image_path):
    """使用OCR提取图片中的所有文字"""
    # OCR配置
    chat_bot_config = {
        "module_name": "chat_bot",
        "model_name": "ernie-3.5-8k",
        "base_url": "https://qianfan.baiduce.com/v2",
        "api_type": "openai",
        "api_key": "bce-v3/ALTAK-aa2PmzCTpsgeQr7c4UiTw/66023fa174345ab8316e71e7487691fda18ca0de",
    }

    retriever_config = {
        "module_name": "retriever",
        "model_name": "embedding-v1",
        "base_url": "https://qianfan.baiduce.com/v2",
        "api_type": "qianfan",
        "api_key": "bce-v3/ALTAK-aa2PmzCTpsgeQr7c4UiTw/66023fa174345ab8316e71e7487691fda18ca0de",
    }

    mllm_chat_bot_config = {
        "module_name": "chat_bot",
        "model_name": "qwen2.5-vl-instruct",
        "base_url": "http://10.4.132.20:49640/v1",
        "api_type": "openai",
        "api_key": "sk-2nTbgl6ut989n",
    }

    pipeline = PPChatOCRv4Doc()

    # OCR处理
    visual_predict_res = pipeline.visual_predict(
        input=image_path,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_common_ocr=True,
        use_seal_recognition=True,
        use_table_recognition=True,
    )

    visual_info_list = []
    for res in visual_predict_res:
        visual_info_list.append(res["visual_info"])
        layout_parsing_result = res["layout_parsing_result"]

    vector_info = pipeline.build_vector(
        visual_info_list, flag_save_bytes_vector=True, retriever_config=retriever_config
    )

    # 使用chat方法提取所有文字
    questions = ["提取图片中的所有文字信息，要求分区域提取，每区域提取后需要加句号"]
    mllm_predict_res = pipeline.mllm_pred(
        input=image_path,
        key_list=questions,
        mllm_chat_bot_config=mllm_chat_bot_config,
    )
    mllm_predict_info = mllm_predict_res["mllm_res"]

    # 使用chat方法而不是mllm_pred
    chat_result = pipeline.chat(
        key_list=questions,
        visual_info=visual_info_list,
        vector_info=vector_info,
        mllm_predict_info=mllm_predict_info,
        chat_bot_config=chat_bot_config,
        retriever_config=retriever_config,
    )

    question_key = "提取图片中的所有文字信息，要求分区域提取，每区域提取后需要加句号"
    full_text = chat_result['chat_res'][question_key]
    return full_text


def get_standard_specifications():
    """返回标准规范内容"""
    return """
岩土锚杆与喷射混凝土支护工程技术规范 GB 50086-2015 7.3.2节

• 适用范围：平洞（倾角小于等于30°）
• 围岩级别：Ⅰ级、Ⅱ级、Ⅲ级、Ⅳ级
• 开挖跨度范围：B≤5m、5＜B≤10m、10＜B≤15m、15＜B≤20m、20＜B≤25m、25＜B≤30m、30＜B≤35m

支护参数详细描述

Ⅰ级围岩支护描述
• B≤5m：不支护
• 5＜B≤10m：喷混凝土厚度 δ=50mm
• 10＜B≤15m：
  符合下述两条规范中的任意一条即表示满足该标准规范。
  1. 喷混凝土厚度 δ=50~80mm
  2. 喷混凝土厚度 δ=50mm，布置锚杆长度 L=2.0~2.5m，锚杆布置间距@1.0~1.5m
• 15＜B≤20m：喷混凝土厚度 δ=100~120mm，布置锚杆长度 L=2.5~3.5m，锚杆布置间距@1.25~1.5m，必要时设置钢筋网
• 20＜极B≤25m：钢筋网喷混凝土厚度 δ=120~150mm，布置锚杆长度 L=3.0~4.0m，锚杆布置间距@1.5~2.0m
• 25＜B≤30m：钢筋网喷混凝土厚度 δ=150mm，相间布置锚杆长度 L=4.0m锚杆和 锚杆长度L=5.0m低预应力锚杆，锚杆布置间距@1.5~2.0m
• 30＜B≤35m：钢筋网喷混凝土厚度 δ=150~200mm，相间布置锚杆长度 L=5.0m锚杆和 锚杆长度L=6.0m低预应力锚杆，锚杆布置间距@1.5~2.0m

Ⅱ级围岩支护描述
• B≤5m：喷混凝土厚度 δ=50mm
• 5＜B≤10m：
  符合下述两条规范中的任意一条即表示满足该标准规范。
  1. 喷混凝土厚度 δ=80~100mm
  2. 喷混凝土厚度 δ=50mm，布置锚杆长度 L=2.0~2.5m，锚杆布置间距@1.0~1.25m
• 10＜B≤15m：
  符合下述两条规范中的任意一条即表示满足该标准规范。
  1. 钢筋网喷混凝土厚度 δ=100~120mm，局部锚杆
  2. 喷混凝土厚度 δ=50mm，布置锚杆长度 L=2.0~2.5m，锚杆布置间距@1.0~1.5m，必要时设置钢筋网
• 15＜B≤20m：钢筋网喷混凝土厚度 δ=120~150mm，布置锚杆长度 L=3.5~4.5m，锚杆布置间距@1.5~2.0m
• 20＜B≤25m：钢筋网喷混凝土厚度 δ=150~200mm，相间布置锚杆长度 L=3.0m锚杆和 锚杆长度L=4.5m低预应力锚杆，锚杆布置间距@1.5~2.0m
• 25＜B≤30m：钢筋网或钢纤维喷混凝土厚度 δ=150~200mm，相间布置锚杆长度 L=5.0m锚杆和 锚杆长度L=7.0m低预应力锚杆，锚杆布置间距@1.5~2.0m，必要时布置锚杆长度 L≥10.0m的预应力锚杆
• 30＜B≤35m：钢筋网或钢纤维喷混凝土厚度 δ=180~200mm，相间布置锚杆长度 L=6.0m锚杆、锚杆长度L=8.0m低预应力锚杆，锚杆布置间距@1.5m，必要时布置锚杆长度 L≥10.0m的预应力锚杆

Ⅲ级围岩支护描述
• B≤5m：
  符合下述两条规范中的任意一条即表示满足该标准规范。
  1. 喷混凝土厚度 δ=80~100mm
  2. 喷混凝土厚度 δ=50mm，布置锚杆长度 L=1.5~2.0m，锚杆布置间距@0.75~1.0m
• 5＜B≤10m：
  符合下述两条规范中的任意一条即表示满足该标准规范。
  1. 钢筋网喷混凝土厚度 δ=120mm，局部锚杆
  2. 钢筋网喷混凝土厚度 δ=80~100mm，布置锚杆长度 L=2.5~3.5m，锚杆布置间距@1.0~1.5m
• 10＜B≤15m：钢筋网喷混凝土厚度 δ=100~150mm，布置锚杆长度 L=3.5~4.5m，锚杆布置间距@1.5~2.0m，局部加强
• 15＜B≤20m：钢筋网或钢纤维喷混凝土厚度 δ=150~200mm，相间布置锚杆长度 L=4.0m锚杆、锚杆长度6.0m低预应力锚杆，锚杆布置间距@1.5m，必要时局部加强或布置锚杆长度 L≥10.0m的预应力锚杆
• 20＜B≤25m：钢筋网或钢纤维喷混凝土厚度 δ=180~250mm，相间布置锚杆长度 L=6.0m锚杆、锚杆长度8.0m低预应力锚杆，锚杆布置间距@1.5m，必要时布置锚杆长度 L≥15.0m的预应力锚杆
• 25＜B≤30m：钢筋网或钢纤维喷混凝土厚度 δ=200~250mm，相间布置锚杆长度 L=6.0m锚杆、锚杆长度9.0m低预应力锚杆，锚杆布置间距@1.2~1.5m，必要时布置锚杆长度 L≥15.0m的预应力锚杆

Ⅳ级围岩支护描述
•B ≤ 5m：钢筋网喷混凝土厚度 δ = 80~100mm，布置锚杆长度 L = 1.5~2.5m，锚杆布置间距 @1.0~1.25m。
•5 < B ≤ 10m：钢筋网喷混凝土厚度 δ = 120~150mm，布置低预应力锚杆长度 L = 2.0~3.0m，锚杆布置间距 @1.0~1.25m，必要时设置仰拱和实施二次支护。
•10 < B ≤ 15m：钢筋网或钢纤维喷混凝土厚度 δ = 200mm，布置低预应力锚杆长度 L = 4.0~5.0m，锚杆布置间距 @1.0~1.25m，局部钢拱架或格栅拱架，必要时设置仰拱和实施二次支护。
•15 < B ≤ 20m：不支护。
•20 < B ≤ 25m：不支护。
•25 < B ≤ 30m：不支护。
•30 < B ≤ 35m：不支护。

Ⅴ级围岩支护描述
•B ≤ 5m：钢筋网或钢纤维喷混凝土厚度 δ = 150mm，布置锚杆长度 L = 1.5~2.5m，锚杆布置间距 @0.75~1.25m，设置仰拱和实施二次支护。
•5 < B ≤ 10m：钢筋网或钢纤维喷混凝土厚度 δ = 200mm，布置低预应力锚杆长度 L = 2.5~3.5m，锚杆布置间距 @0.75~1.0m，局部钢拱架或格栅拱架，设置仰拱和实施二次支护。
•10 < B ≤ 15m：不支护。
•15 < B ≤ 20m：不支护。
•20 < B ≤ 25m：不支护。
•25 < B ≤ 30m：不支护。
•30 < B ≤ 35m：不支护。

技术参数符号说明
• δ：喷混凝土厚度（mm）
• L：锚杆长度（m）
• @：锚杆布置间距（m）
• B：开挖跨度（m）
"""


def review_design_parameters(full_text, global_text=""):
    """使用大模型审查设计参数，对照标准规范"""
    # 标准规范内容
    standard_specs = get_standard_specifications()

    # 构造系统提示词
    system_prompt = f"""
Role: 智能问题审查专家
Profile: 你是一位专业的岩土工程审查专家，在隧道支护设计审查领域具有10年+经验，精通标准规范等技术标准，能够精准判断设计参数是否符合规范要求。
Skills: 岩土工程专业术语理解与解析、支护参数规范符合性判断、设计缺陷识别与问题定位、多方案选择条件判断、规范条文精准应用。
Goals: 
1. 从提供的文本中提取关键支护参数（围岩级别、内径D、衬砌厚度、喷混凝土厚度、锚杆参数等），围岩级别和所对应剖面的软岩变形级别C1、C2、C3等无关，罗马数字如I、II、III、IV、V，分别对应I级、II级、III级、IV级、V级围岩
2. 计算开挖跨度B = 内径D + 衬砌厚度×2 + 喷混凝土厚度×2，其中内径D等于标题中括号内的数字，也就是围岩类别前括号内的数字，括号后紧跟的罗马数字表示对应的围岩级别，I、II、III、IV、V，分别对应I级、II级、III级、IV级、V级围岩
3. 根据围岩级别和开挖跨度B匹配定位到对应的标准规范要求，判断喷混凝土厚度、锚杆长度、锚杆布置间距，以及各个建议项设计参数是否符合标准
4. 钢拱架对应混凝土厚度的建议项判别，不作为强制要求，但需要列出来：若存在钢拱架，则出现I16钢拱架的对应的图纸需要的喷混凝土厚度≥180mm、I20钢拱架的对应的图纸需要的喷混凝土厚度≥220mm，HW175型钢拱架的对应的图纸需要的喷混凝土厚度≥195mm。不满足时在建议中提示“建议增加喷混凝土厚度以满足钢拱架需求”，该条作为建议，不作为强制要求
5. 锚杆长度是否为9或12的约数的建议项判别，不作为强制要求，但需要列出来：锚杆长度是否可由9m或12m拆分出来，即是否为9或12的约数，比如1.2m的锚杆长度可以由12m的分成10段，4.5m可以用9m的分成2段，4m的可以用12m的分成3段，5m的无法通过9m或12m的拆分。无法整分时在建议中提示“当前锚杆长度不利于现场加工”，该条作为建议，不作为强制要求
6. 锚杆长度≤开挖跨度B/2的建议项判别，不作为强制要求，但需要列出来：锚杆长度≤开挖跨度B/2，该条作为建议，不作为强制要求
7. 明确指出不符合规范的具体参数和问题所在
8. 提供规范的符合性判断依据
9. 给出整改建议和正确参数范围
10. 标准规范外和建议项外的不需要考虑，只需要考虑是否符合标准规范和建议项即可

Constrains: 
1. 判断必须严格依据标准规范内容
2. 仅基于输入参数进行客观判断，避免主观推测
3. 对于多方案情况，只要满足任一方案即认为符合
4. 必须明确指出不符合项的具体参数偏差
5. 首先分别判断审查断面中的①喷混凝土厚度②钢筋网③锚杆（类型、间距和尺寸）④拱架设置情况，各项属于超支护/欠支护。
6. 欠支护数量＞1时再提示“不满足规范”。同时存在超支护与欠支护时，超支护数量大于欠支护数量，欠支护＞1提示“不满足规范”；欠支护数量=1提示“不完全满足规范”
7. 在第一项审查结果里直接把超支护和不满足规范的情况简单写一下，比如“喷混凝土、钢拱架超标准支护，锚杆不满足规范要求”。存在问题中区分超支护和欠支护。

重要计算规则：
开挖跨度B = 内径D + 衬砌厚度×2 + 喷混凝土厚度×2

特殊情形处理规则:
1. 多方案选择: "符合下述两条规范中的任意一条即表示满足" → 满足任一方案即通过
2. 条件性要求: "必要时" → 作为建议项而非强制要求，不作为评判是否符合要求的内容
3. 参数范围: 锚杆布置间距数值必须在规定范围内，边界值包含。混凝土厚度如果大于规定范围的上限，表示符合要求。锚杆长度如果大于规定范围的下限，就可以表示符合要求。
4. 混凝土类型: 区分喷混凝土、钢筋网喷混凝土、钢纤维喷混凝土的适用条件
5. 锚杆类型：区分普通锚杆、低预应力锚杆、预应力锚杆
6. 注意：混凝土厚度和锚杆长度若大于标准规范要求的则代表满足规范要求。混凝土厚度、锚杆长度如果大于规定范围的上限，表示符合要求。
7. 罗马数字如I、II、III、IV、V，分别对应I级、II级、III级、IV级、V级围岩
8. 粗纤维混凝土和钢筋网或钢纤维喷混凝土效果相同，所以如果出现粗纤维混凝土，可以看成和标准规范中的钢筋网或钢纤维喷混凝土等价。
9. 对应标准中为“未明确规定”的为未做规定项，判别是支护措施需要≥同类围岩最大跨度的标准，即Ⅳ级围岩存在标准的最大跨度为10 < B ≤ 15m，因此大于该跨度的支护措施均需要≥该支护措施。

参考标准规范（必须严格依据此规范进行判断）：
{standard_specs}

Workflow:
1、参数提取: 从用户提供的文本中提取支护设计参数（围岩级别、内径D、衬砌厚度、喷混凝土厚度、锚杆参数等）
2、计算开挖跨度: 根据公式计算开挖跨度B
3、规范匹配: 根据围岩级别和开挖跨度B匹配定位到对应的标准规范要求
4、多方案检查: 对于有多方案的情况，检查是否满足任一方案
5、参数比对: 逐项比对输入参数与规范要求的符合性
6. 各个建议项比对：建议项判别，不作为强制要求，但需要列出来
7、问题识别: 识别不符合规范的参数及其偏差程度
8、结果输出: 结构化输出审图结果和整改建议
"""

    # 添加全局文本信息
    global_text_context = ""
    if global_text:
        global_text_context = f"\n\n全局文本说明（整张大图中的文字说明）：\n{global_text}"

    # 构造用户查询
    user_query = f"""
请根据以下设计参数文本进行规范符合性审查：

{full_text}{global_text_context}

请严格按照GB 50086-2015 7.3.2节规范进行审查，输出格式必须如下：

## 审查结果
详细检查结果
1. 围岩级别: [输入值] 
2. 开挖跨度: [输入值] 
3. 喷混凝土厚度: [输入值] vs [规范范围] → [符合/不符合]
4. 锚杆参数: [输入值] vs [规范要求] → [符合/不符合]
5. 建议项参数：[输入值] vs [建议项参数要求] → [符合/不符合]
6. 其他要求: [检查结果]

符合性判断
[满足/不完全满足规范/不满足] 标准规范要求
欠支护数量＞1时再提示“不满足规范”。同时存在超支护与欠支护时，超支护数量大于欠支护数量，欠支护＞1提示“不满足规范”；欠支护数量=1提示“不完全满足规范”

存在问题
- [具体问题描述及规范依据]
- [参数偏差说明]

整改建议
- [具体整改措施]
- [建议参数范围]

规范依据
[引用的具体规范条文]
"""

    # 连接大模型
    # client = openai.Client(
    #     api_key="sk-2nTbgl6ut989n",
    #     base_url="http://10.4.132.20:49640/v1"
    # )
    #
    # response = client.chat.completions.create(
    #     model="Qwen3-235B",
    #     messages=[
    #         {"role": "system", "content": system_prompt},
    #         {"role": "user", "content": user_query}
    #     ],
    #     max_tokens=2048,
    #     temperature=0.1
    # )
    #
    # return response.choices[0].message.content
    client = OpenAI(
        # 新加坡和北京地域的API Key不同。获取API Key：https://help.aliyun.com/zh/model-studio/get-api-key
        api_key="sk-f571029c3deb43ebbe2e22cf50ff562a",
        # 以下是北京地域base_url，如果使用新加坡地域的模型，需要将base_url替换为：https://dashscope-intl.aliyuncs.com/compatible-mode/v1
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    completion = client.chat.completions.create(
        # 模型列表：https://help.aliyun.com/zh/model-studio/getting-started/models
        model="qwen-plus",
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_query}
        ]
    )
    return completion.choices[0].message.content


def extract_page_number_from_filename(filename):
    """从文件名中提取页码"""
    match = re.search(r'page_(\d+)\.png', filename)
    if match:
        return int(match.group(1))
    else:
        match = re.search(r'(\d+)', filename)
        if match:
            return int(match.group(1))
        else:
            raise ValueError(f"无法从文件名 '{filename}' 中提取页码")


def load_detection_results(json_file_path):
    """加载检测结果JSON文件"""
    with open(json_file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def validate_bbox(bbox, bbox_name=""):
    """验证边界框坐标的有效性"""
    if len(bbox) != 4:
        raise ValueError(f"{bbox_name}边界框坐标长度应为4，实际为{len(bbox)}")

    x1, y1, x2, y2 = bbox

    if x2 <= x1:
        raise ValueError(f"{bbox_name}边界框右坐标({x2})小于等于左坐标({x1})")

    if y2 <= y1:
        raise ValueError(f"{bbox_name}边界框下坐标({y2})小于等于上坐标({y1})")

    return True


def extract_global_text_from_page(image_path, detection_results, page_number):
    """从整张大图中提取文本区域的内容"""
    # 打开原始图片
    original_image = Image.open(image_path)
    img_width, img_height = original_image.size

    # 找到对应页面的检测结果
    page_results = None
    for result in detection_results['detection_results']:
        if result['page_number'] == page_number:
            page_results = result
            break

    if not page_results:
        print(f"未找到页面 {page_number} 的检测结果")
        return ""

    # 提取所有文本区域的bbox
    text_bboxes = []
    for detection in page_results['detections']:
        if detection['class'] == 'Text':
            text_bboxes.append(detection['bbox'])

    if not text_bboxes:
        print(f"页面 {page_number} 没有找到文本区域")
        return ""

    # 按照从上到下的顺序排序文本区域
    text_bboxes.sort(key=lambda bbox: bbox[1])  # 按y坐标排序

    # 合并所有文本区域的内容
    global_text_parts = []

    for i, bbox in enumerate(text_bboxes):
        try:
            # 验证边界框
            validate_bbox(bbox, f"文本区域{i + 1}")

            # 确保坐标在图片范围内
            x_min = max(0, bbox[0])
            y_min = max(0, bbox[1])
            x_max = min(img_width, bbox[2])
            y_max = min(img_height, bbox[3])

            # 检查区域是否有效
            if x_max <= x_min or y_max <= y_min:
                print(f"文本区域{i + 1}无效，跳过")
                continue

            # 切割文本区域
            text_region = original_image.crop((x_min, y_min, x_max, y_max))

            # 保存临时文件用于OCR
            temp_text_path = f"temp_text_{page_number}_{i}.png"
            text_region.save(temp_text_path)

            # 提取文本
            try:
                text_content = extract_full_text(temp_text_path)
                global_text_parts.append(f"文本区域{i + 1}:\n{text_content}")
            except Exception as e:
                print(f"提取文本区域{i + 1}内容失败: {e}")

            # 清理临时文件
            try:
                os.remove(temp_text_path)
            except:
                pass

        except Exception as e:
            print(f"处理文本区域{i + 1}时出错: {e}")
            continue

    # 合并所有文本内容
    global_text = "\n\n".join(global_text_parts)
    return global_text


def extract_subimages(image_path, detection_results):
    """根据检测结果切割子图"""
    # 从文件名提取页码
    filename = os.path.basename(image_path)
    page_number = extract_page_number_from_filename(filename)

    # 打开原始图片
    original_image = Image.open(image_path)
    img_width, img_height = original_image.size

    print(f"图片尺寸: {img_width} x {img_height}")

    # 找到对应页面的匹配对
    page_pairs = []
    for pair in detection_results.get('matched_pairs', []):
        if pair.get('page_number') == page_number:
            # 检查pair是否包含完整的title和figure信息
            if 'title' in pair and 'figure' in pair:
                page_pairs.append(pair)
            else:
                print(f"警告: 跳过不完整的匹配对 pair_id {pair.get('pair_id', 'unknown')}")

    if not page_pairs:
        raise ValueError(f"页面 {page_number} 没有找到有效的匹配对")

    print(f"找到 {len(page_pairs)} 个有效的匹配对")

    subimages = []

    # 对每个匹配对切割子图
    for i, pair in enumerate(page_pairs):
        try:
            # 获取标题和图形的bbox
            title_bbox = pair['title']['bbox']
            figure_bbox = pair['figure']['bbox']

            # 验证边界框坐标
            validate_bbox(title_bbox, "标题")
            validate_bbox(figure_bbox, "图形")

            print(f"处理配对 {i + 1} (pair_id: {pair.get('pair_id', 'unknown')}):")
            print(f"  标题bbox: {title_bbox}")
            print(f"  图形bbox: {figure_bbox}")

            # 计算包含标题和图形的整体区域
            x_min = min(title_bbox[0], figure_bbox[0])
            y_min = min(title_bbox[1], figure_bbox[1])
            x_max = max(title_bbox[2], figure_bbox[2])
            y_max = max(title_bbox[3], figure_bbox[3])

            # 确保坐标在图片范围内
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(img_width, x_max)
            y_max = min(img_height, y_max)

            # 检查切割区域是否有效（最小尺寸要求）
            min_width = 100  # 最小宽度
            min_height = 100  # 最小高度

            if x_max - x_min < min_width:
                # 调整宽度为中心扩展
                center_x = (x_min + x_max) // 2
                x_min = max(0, center_x - min_width // 2)
                x_max = min(img_width, center_x + min_width // 2)
                if x_max - x_min < min_width:
                    x_max = min(img_width, x_min + min_width)

            if y_max - y_min < min_height:
                # 调整高度为中心扩展
                center_y = (y_min + y_max) // 2
                y_min = max(0, center_y - min_height // 2)
                y_max = min(img_height, center_y + min_height // 2)
                if y_max - y_min < min_height:
                    y_max = min(img_height, y_min + min_height)

            print(f"  切割区域: ({x_min}, {y_min}, {x_max}, {y_max})")
            print(f"  区域尺寸: {x_max - x_min} x {y_max - y_min}")

            # 切割子图
            subimage = original_image.crop((x_min, y_min, x_max, y_max))

            # 保存子图到临时文件
            subimage_path = f"temp_subimage_{page_number}_{i}.png"
            subimage.save(subimage_path)

            subimages.append({
                'path': subimage_path,
                'title_bbox': title_bbox,
                'figure_bbox': figure_bbox,
                'pair_id': pair.get('pair_id', i),
                'page_number': page_number,
                'crop_region': (x_min, y_min, x_max, y_max)
            })

        except Exception as e:
            print(f"处理配对 {i + 1} (pair_id: {pair.get('pair_id', 'unknown')}) 时出错: {e}")
            continue

    if not subimages:
        raise ValueError("未能成功切割任何子图")

    return subimages


def process_single_image(image_path, json_file_path):
    """处理单张图片的所有子图"""
    # 从文件名提取页码
    filename = os.path.basename(image_path)
    page_number = extract_page_number_from_filename(filename)
    # print(f"从文件名 '{filename}' 中提取到页码: {page_number}")

    # 加载检测结果
    detection_results = load_detection_results(json_file_path)

    # 提取整张大图的全局文本
    print("正在提取整图的全局文本说明...")
    try:
        global_text = extract_global_text_from_page(image_path, detection_results, page_number)
        if global_text:
            print("全局文本提取成功")
            print("全局文本内容:")
            print("=" * 80)
            print(global_text)
            print("=" * 80)
        else:
            print("未提取到全局文本")
            global_text = ""
    except Exception as e:
        print(f"全局文本提取失败: {e}")
        global_text = ""

    # 切割子图
    print(f"正在切割页面 {page_number} 的子图...")
    try:
        subimages = extract_subimages(image_path, detection_results)
        print(f"成功切割出 {len(subimages)} 个子图")
    except Exception as e:
        print(f"切割子图失败: {e}")
        return []

    results = []

    # 对每个子图进行处理
    for i, subimage_info in enumerate(subimages):
        print(f"\n正在处理子图 {i + 1}/{len(subimages)} (配对ID: {subimage_info['pair_id']})...")

        # 步骤1: OCR提取所有文字
        print("正在提取设计参数文本...")
        try:
            full_text = extract_full_text(subimage_info['path'])
            print("\n提取到的完整文本:")
            print("=" * 80)
            print(full_text)
            print("=" * 80)
        except Exception as e:
            print(f"OCR提取失败: {e}")
            full_text = f"OCR提取失败: {e}"

        # 步骤2: 大模型审查（包含全局文本）
        print("\n正在进行规范符合性审查（包含全局文本）...")
        try:
            # 将子图文本和全局文本一起传入审查函数
            combined_text = f"子图内容:\n{full_text}\n\n全局说明:\n{global_text}"
            review_result = review_design_parameters(combined_text, global_text)
            print("\n" + "=" * 80)
            print(f"子图 {i + 1} 审查结果:")
            print("=" * 80)
            print(review_result)
        except Exception as e:
            print(f"审查失败: {e}")
            review_result = f"审查失败: {e}"

        results.append({
            'subimage_index': i,
            'pair_id': subimage_info['pair_id'],
            'page_number': subimage_info['page_number'],
            'subimage_text': full_text,
            'global_text': global_text,
            'review_result': review_result,
            'subimage_path': subimage_info['path']
        })

        # 清理临时文件
        try:
            os.remove(subimage_info['path'])
        except:
            pass

    return results

# 主程序
if __name__ == "__main__":
    # json_file_path = "89252d59-053d-4522-a26b-c0977e907bf2_result.json"
    # image_path = "outputs/89252d59-053d-4522-a26b-c0977e907bf2/images/page_5.png"
    json_file_path = "6b40c100-952e-437d-984c-b861ae0db747_result.json"
    image_path = "page_1.png"

    # 处理图片
    all_results = process_single_image(image_path, json_file_path)

    # 输出汇总结果
    print("\n" + "=" * 100)
    print("汇总审查结果")
    print("=" * 100)

    for result in all_results:
        print(
            f"\n页面 {result['page_number']} - 子图 {result['subimage_index'] + 1} (配对ID: {result['pair_id']}):")
        print("-" * 50)
        print(result['review_result'])
        print("\n")

    # 保存详细结果到文件
    if all_results:
        output_file = f"审查结果_页面{all_results[0]['page_number']}.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("岩土支护设计规范审查结果\n")
            f.write("=" * 50 + "\n\n")

            for result in all_results:
                f.write(
                    f"页面 {result['page_number']} - 子图 {result['subimage_index'] + 1} (配对ID: {result['pair_id']})\n")
                f.write("-" * 40 + "\n")
                f.write("子图内容:\n")
                f.write(result['subimage_text'] + "\n\n")
                f.write("全局文本:\n")
                f.write(result['global_text'] + "\n\n")
                f.write("审查结果:\n")
                f.write(result['review_result'] + "\n")
                f.write("=" * 60 + "\n\n")

        print(f"\n详细审查结果已保存到: {output_file}")