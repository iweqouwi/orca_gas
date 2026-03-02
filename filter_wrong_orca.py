import os
import shutil
import argparse

# 定义允许的合规配体名称
ALLOWED_LIGANDS = {'MOL', 'LIG', 'UNK'}

def get_ligand_from_log(log_path):
    """
    从 log.out 文件中解析配体名称。
    目标行格式示例: [*] 正在处理数据: 距离截断=21.0Å, 配体=MOL
    """
    target_marker = "配体="
    
    try:
        with open(log_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 查找包含目标标记的行
                if target_marker in line and "[*] 正在处理数据" in line:
                    # 分割字符串获取配体名
                    # line example: "[*] 正在处理数据: 距离截断=21.0Å, 配体=MOL\n"
                    parts = line.strip().split(target_marker)
                    if len(parts) > 1:
                        # 获取等号后面的部分，并去除可能的空格
                        ligand_name = parts[1].strip()
                        return ligand_name
    except Exception as e:
        print(f"[!] 读取文件出错 {log_path}: {e}")
        return None
    
    return None

def process_directories(parent_dir, execute_delete):
    """
    遍历父目录并清理不符合要求的子目录
    """
    if not os.path.exists(parent_dir):
        print(f"错误: 目录 '{parent_dir}' 不存在。")
        return

    subdirs = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]
    
    print(f"正在扫描目录: {parent_dir}")
    print(f"发现 {len(subdirs)} 个子目录。")
    print("-" * 50)

    deleted_count = 0
    kept_count = 0
    error_count = 0

    for subdir in subdirs:
        subdir_path = os.path.join(parent_dir, subdir)
        log_path = os.path.join(subdir_path, "log.out")

        # 检查 log.out 是否存在
        if not os.path.exists(log_path):
            print(f"[跳过] {subdir}: 未找到 log.out")
            error_count += 1
            continue

        # 获取配体名称
        ligand_name = get_ligand_from_log(log_path)

        if ligand_name:
            # 核心判断逻辑
            if ligand_name in ALLOWED_LIGANDS:
                # 合法，保留
                kept_count += 1
                # print(f"[保留] {subdir}: 配体是 {ligand_name}") # 如果不想刷屏可以注释掉
            else:
                # 非法，准备删除
                print(f"[发现错误] {subdir}: 配体名为 '{ligand_name}' (不在允许列表中)")
                
                if execute_delete:
                    try:
                        shutil.rmtree(subdir_path)
                        print(f"    -> 已删除文件夹: {subdir_path}")
                        deleted_count += 1
                    except Exception as e:
                        print(f"    -> 删除失败: {e}")
                else:
                    print(f"    -> [Dry Run] 可以在这里删除。请使用 --force 参数执行实际删除。")
                    deleted_count += 1 # 计数统计用
        else:
            print(f"[警告] {subdir}: 在 log.out 中未找到配体信息行")
            error_count += 1

    print("-" * 50)
    print("处理完成统计:")
    if not execute_delete:
        print("**当前为预览 (Dry Run) 模式，未删除任何文件**")
    print(f"正常文件夹 (保留): {kept_count}")
    print(f"错误文件夹 ({'已删除' if execute_delete else '待删除'}): {deleted_count}")
    print(f"无法解析/无日志: {error_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="清理 ORCA 结果目录，删除配体名称错误的子文件夹。")
    
    # 位置参数：父目录路径
    parser.add_argument("--dir", default="/ampha/tenant/fyust/private/user/houkun/Process_protein/orca_files",help="包含子目录的父文件夹路径 (例如: ./orca_files)")
    
    # 可选参数：强制执行删除
    parser.add_argument("--force", action="store_true", help="强制执行删除操作。如果不加此参数，脚本仅打印将要删除的文件（预览模式）。")

    args = parser.parse_args()

    process_directories(args.dir, args.force)