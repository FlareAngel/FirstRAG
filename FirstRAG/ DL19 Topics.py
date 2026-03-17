from pyserini.search import get_topics

# 获取 DL19 passage topics
topics = get_topics("dl19-passage")

# 查看结构
print(type(topics))        # dict
print(list(topics.items())[:3])  # 看前3条

# 输出格式：
# {1110199: {'title': 'why did the us voluntarily enter ww1', 'description': '...', 'narrative': '...'},
#  156493:  {'title': 'do goldfish grow', ...},
#  ...}