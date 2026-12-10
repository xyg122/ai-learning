from pathlib import Path

p = Path("papers/Caerus.pdf")
print("相对路径：", p)
print("绝对路径：", p.resolve())
print("文件名：", p.name)
print("所在文件夹：", p.parent)
print("文件存在吗：", p.exists())

print("\npapers 里的 PDF：")
for f in Path("papers").glob("*.pdf"):
    print("  ", f, "→ 文件名：", f.name)