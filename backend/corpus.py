"""
Pure-Text Corpus Manager: supports pasted text and .txt / .md / .pdf / .docx files.
"""
from __future__ import annotations
import io
import uuid
from dataclasses import dataclass, asdict
from typing import List


STARTER_PRESETS = {
    "poems": {
        "name": "内置示例 · 经典古诗 30 首",
        "text": "\n".join([
            "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
            "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
            "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
            "红豆生南国，春来发几枝。愿君多采撷，此物最相思。",
            "空山不见人，但闻人语响。返景入深林，复照青苔上。",
            "独坐幽篁里，弹琴复长啸。深林人不知，明月来相照。",
            "松下问童子，言师采药去。只在此山中，云深不知处。",
            "千山鸟飞绝，万径人踪灭。孤舟蓑笠翁，独钓寒江雪。",
            "故人西辞黄鹤楼，烟花三月下扬州。孤帆远影碧空尽，唯见长江天际流。",
            "朝辞白帝彩云间，千里江陵一日还。两岸猿声啼不住，轻舟已过万重山。",
            "日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。",
            "两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。",
            "好雨知时节，当春乃发生。随风潜入夜，润物细无声。",
            "碧玉妆成一树高，万条垂下绿丝绦。不知细叶谁裁出，二月春风似剪刀。",
            "等闲识得东风面，万紫千红总是春。胜日寻芳泗水滨，无边光景一时新。",
            "小荷才露尖尖角，早有蜻蜓立上头。泉眼无声惜细流，树阴照水爱晴柔。",
            "接天莲叶无穷碧，映日荷花别样红。毕竟西湖六月中，风光不与四时同。",
            "停车坐爱枫林晚，霜叶红于二月花。远上寒山石径斜，白云生处有人家。",
            "月落乌啼霜满天，江枫渔火对愁眠。姑苏城外寒山寺，夜半钟声到客船。",
            "清明时节雨纷纷，路上行人欲断魂。借问酒家何处有，牧童遥指杏花村。",
            "爆竹声中一岁除，春风送暖入屠苏。千门万户曈曈日，总把新桃换旧符。",
            "独在异乡为异客，每逢佳节倍思亲。遥知兄弟登高处，遍插茱萸少一人。",
            "劝君更尽一杯酒，西出阳关无故人。渭城朝雨浥轻尘，客舍青青柳色新。",
            "海内存知己，天涯若比邻。城阙辅三秦，风烟望五津。",
            "野火烧不尽，春风吹又生。离离原上草，一岁一枯荣。",
            "谁知盘中餐，粒粒皆辛苦。锄禾日当午，汗滴禾下土。",
            "慈母手中线，游子身上衣。临行密密缝，意恐迟迟归。",
            "春风又绿江南岸，明月何时照我还。京口瓜洲一水间，钟山只隔数重山。",
            "不识庐山真面目，只缘身在此山中。横看成岭侧成峰，远近高低各不同。",
            "山重水复疑无路，柳暗花明又一村。莫笑农家腊酒浑，丰年留客足鸡豚。",
        ])
    },
    "qa": {
        "name": "内置示例 · 中文短问答对话",
        "text": "\n".join([
            "问：你好！\n答：你好呀！我是你亲手训练出来的纯文字小模型。",
            "问：你是谁？\n答：我是一个基于 PyTorch 和 Transformer 从零训练的小语言模型。",
            "问：Transformer 的核心是什么？\n答：核心是自注意力机制，用 Q、K、V 矩阵乘法让每个字融合上下文信息。",
            "问：什么是分词？\n答：分词就是查字典，把文字转换成整数编号，再通过词表矩阵变成向量。",
            "问：什么是损失函数？\n答：交叉熵损失用来衡量模型猜下一个字猜得准不准，Loss 越小越准确。",
            "问：反向传播有什么用？\n答：反向传播根据 Loss 计算每个权重矩阵的梯度，然后用 AdamW 优化器更新参数。",
            "问：猫喜欢吃什么？\n答：小猫最喜欢吃鲜美的小鱼干，还会发出呼噜呼噜的声音。",
            "问：狗喜欢啃什么？\n答：小狗喜欢啃香喷喷的骨头，见到主人会开心得摇尾巴。",
            "问：太阳从哪边升起？\n答：太阳每天清晨从东方升起，傍晚在西方落下。",
            "问：一年有几个季节？\n答：一年有春、夏、秋、冬四个季节，各有不同的风景。",
            "问：Python 适合做什么？\n答：Python 语法简洁，非常适合人工智能、深度学习、数据分析和后端开发。",
            "问：显存不够怎么办？\n答：可以调小 batch size、减小模型维度 d_model 或开启混合精度训练。",
            "问：温度 Temperature 是什么？\n答：温度控制生成文字的随机性，温度低更严谨，温度高更有创意。",
            "问：KV Cache 有什么作用？\n答：KV Cache 缓存已经算过的历史 K 和 V 向量，让逐字生成速度大大提升。",
            "问：祝我今天开心！\n答：祝你今天心情愉快，写代码一遍通过，训练 Loss 一路丝滑下降！",
        ])
    },
    "stories": {
        "name": "内置示例 · 极简童话短故事",
        "text": "\n".join([
            "森林里住着一只橘色的小猫，它每天早上都会去小河边看蓝色的天空和游来游去的小鱼。",
            "小猫的名字叫阿橘，它最喜欢在阳光温暖的草地上打滚，然后追着白色的蝴蝶跑。",
            "有一天，阿橘在树下遇到了一只爱啃骨头的小黄狗，它们很快就成了最好的朋友。",
            "小黄狗带着阿橘走过弯弯的小木桥，桥下的溪水清澈见底，发出叮叮咚咚的声音。",
            "在山坡上的苹果树下，一只聪明的小鸟正在枝头唱歌，红彤彤的大苹果挂满了树枝。",
            "风轻轻吹过，一颗熟透的红苹果掉在柔软的草地上，阿橘和小黄狗开心地分享了甜美的果实。",
            "傍晚时分，天边染上了金黄色的晚霞，萤火虫提着小小的灯笼从草丛里飞了出来。",
            "阿橘回到温暖的小木屋，趴在软绵绵的垫子上，听着窗外的晚风，甜甜地进入了梦乡。",
        ])
    }
}


@dataclass
class CorpusDoc:
    id: str
    name: str
    source: str  # "paste" | "file" | "preset"
    chars: int
    preview: str
    text: str


class CorpusManager:
    def __init__(self):
        self.docs: List[CorpusDoc] = []

    def add_text(self, name: str, text: str, source: str = "paste") -> CorpusDoc:
        cleaned = text.replace("\r\n", "\n").strip()
        if not cleaned:
            raise ValueError("文本内容为空")
        doc = CorpusDoc(
            id=uuid.uuid4().hex[:8],
            name=name,
            source=source,
            chars=len(cleaned),
            preview=cleaned[:140].replace("\n", " "),
            text=cleaned,
        )
        self.docs.append(doc)
        return doc

    def add_file(self, filename: str, raw_bytes: bytes) -> CorpusDoc:
        lower = filename.lower()
        if lower.endswith((".txt", ".md", ".csv", ".json", ".py", ".log")):
            try:
                text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw_bytes.decode("gb18030", errors="ignore")
        elif lower.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [p.extract_text() or "" for p in reader.pages]
            text = "\n".join(pages)
        elif lower.endswith(".docx"):
            import docx
            d = docx.Document(io.BytesIO(raw_bytes))
            text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
        else:
            raise ValueError(f"暂不支持的文件格式: {filename}（请上传 .txt / .md / .pdf / .docx）")
        return self.add_text(filename, text, source="file")

    def add_preset(self, preset_key: str) -> CorpusDoc:
        if preset_key not in STARTER_PRESETS:
            raise ValueError(f"未知内置语料: {preset_key}")
        p = STARTER_PRESETS[preset_key]
        return self.add_text(p["name"], p["text"], source="preset")

    def remove(self, doc_id: str) -> bool:
        before = len(self.docs)
        self.docs = [d for d in self.docs if d.id != doc_id]
        return len(self.docs) < before

    def clear(self):
        self.docs.clear()

    def all_texts(self) -> List[str]:
        return [d.text for d in self.docs]

    def summary(self) -> dict:
        return {
            "doc_count": len(self.docs),
            "total_chars": sum(d.chars for d in self.docs),
            "docs": [
                {
                    "id": d.id,
                    "name": d.name,
                    "source": d.source,
                    "chars": d.chars,
                    "preview": d.preview,
                }
                for d in self.docs
            ],
        }
