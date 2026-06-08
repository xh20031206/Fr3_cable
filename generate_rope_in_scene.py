"""生成包含绳索的场景文件"""

def generate_rope_segments(n_segments=40, seg_length=0.005):
    """生成绳索段的 XML"""
    lines = []
    for i in range(n_segments):
        indent = "      " + "  " * i
        lines.append(f'{indent}<body name="seg{i}" pos="{seg_length:.4f} 0 0">')
        lines.append(f'{indent}  <joint type="ball" name="j{i}" damping="0.005" armature="0.0001" stiffness="1.0"/>')
        lines.append(f'{indent}  <geom type="capsule" fromto="0 0 0 {seg_length:.4f} 0 0" size="0.008"')
        lines.append(f'{indent}         mass="0.005" material="rope_mat" condim="4"')
        lines.append(f'{indent}         friction="0.6 0.01 0.01" solref="0.01 1" solimp="0.95 0.99 0.001 0.5 2"/>')

    # 关闭标签
    for i in range(n_segments):
        indent = "      " + "  " * (n_segments - 1 - i)
        lines.append(f'{indent}</body>')

    return "\n".join(lines)

def update_scene_xml():
    """更新场景文件，添加完整绳索"""
    rope_xml = generate_rope_segments(40, 0.005)

    # 读取现有场景文件
    with open("scene.xml", "r", encoding="utf-8") as f:
        content = f.read()

    # 找到绳索段标记的位置
    rope_marker = '<!-- 绳索段 0-39 -->'
    rope_start = content.find(rope_marker)

    # 找到rope_base body的关闭标签
    # 从rope_start开始向后搜索，找到第41个</body>（40个seg + 1个rope_base）
    pos = rope_start
    body_count = 0
    rope_end = -1

    # 首先找到seg0的开始
    seg0_start = content.find('<body name="seg0"', rope_start)
    if seg0_start == -1:
        print("错误：找不到seg0")
        return

    # 从seg0开始计算body标签
    pos = seg0_start
    open_tags = 0

    while pos < len(content):
        # 查找下一个<body或</body>
        next_open = content.find('<body', pos)
        next_close = content.find('</body>', pos)

        if next_close == -1:
            break

        if next_open != -1 and next_open < next_close:
            open_tags += 1
            pos = next_open + 5
        else:
            open_tags -= 1
            if open_tags == 0:
                # 找到了seg0的关闭标签
                rope_end = next_close
                break
            pos = next_close + 7

    if rope_end == -1:
        print("错误：找不到rope_base的关闭标签")
        return

    # 构建新的内容
    # 保留rope_marker之前的内容，添加新的rope_xml，然后添加之后的内容
    # rope_end指向seg0的</body>，我们需要跳过这个关闭标签
    # 找到rope_end之后的下一个换行符
    next_newline = content.find('\n', rope_end)
    if next_newline == -1:
        next_newline = len(content)

    # 从rope_end之后开始（跳过seg0的关闭标签）
    new_content = content[:rope_start] + rope_xml + content[next_newline:]

    # 保存更新后的文件
    with open("scene.xml", "w", encoding="utf-8") as f:
        f.write(new_content)

    print("场景文件已更新")

if __name__ == "__main__":
    update_scene_xml()
