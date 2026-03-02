import os
import gzip
import shutil
import subprocess
import csv
import numpy as np
import parmed as pmd
from pathlib import Path
from scipy.spatial.distance import cdist
# 引入周期表用于将原子序数转为元素符号 (ORCA必须使用标准元素符号)
from parmed.periodic_table import Element
import pytraj as pt

# 2. 定义溶剂名称 (用于最后提取干复合物) => 包括传统PDB和AMBER/CHARMM力场初始化后的PDB文件中的名称(全部防住)
solvent_names = {
    'WAT', 'HOH', 'TIP3', 'TIP4P', 'SOL',              # 水
    'NA', 'NA+', 'Na+', 'CL', 'CL-', 'Cl-',            # 常见盐
    'SOD', 'CLA', 'CAL'                                # Charmm/Amber 其他命名
}
# 常用非配体残基
standard_residues = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'HID', 'HIE', 'HIP', 'CYX', 'CYM', 'ASH', 'GLH', 'LYN', 'ARN', # Amber variants
    'ACE', 'NME', 'NHE', # Caps
    'WAT', 'HOH', 'TIP3', 'TP3', 'TIP4P', 'T4P', # Water
    'NA', 'CL', 'K', 'MG', 'CA', 'ZN', 'LI', 'CS', 'RB', 'IB', # Ions
    'CIO', 'IB', 'K+', 'NA+', 'CL-', 'MG2+', 'CA2+' # Common Ion variants
}

# --- 基础辅助 ---

def decompress_top(gz_path, top_path):
    """解压拓扑文件"""
    gz_path = Path(gz_path)
    top_path = Path(top_path)
    if not top_path.exists():
        if not gz_path.exists():
            raise FileNotFoundError(f"找不到拓扑文件: {gz_path}")
        print(f"[*] 正在解压: {gz_path.name}")
        with gzip.open(gz_path, 'rb') as f_in, open(top_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    return top_path

def get_amber_formal_charge(atom):
    """计算形式电荷 (硬编码逻辑)"""
    resn = atom.residue.name.upper()
    name = atom.name.upper()
    
    # C-末端 / 酸性侧链
    if name == 'OXT': return -1
    if resn == 'ASP' and name == 'OD2': return -1
    if resn == 'GLU' and name == 'OE2': return -1
    if resn == 'CYM' and name == 'SG': return -1 
    if resn == 'CYX' and name == 'SG': return 0 
    
    # 碱性侧链
    if resn in ('LYS', 'ARG', 'HIP') and name in ('NZ', 'NH2', 'ND1'): return 1
    
    # [新增] N-末端处理 (NH3+)
    # 逻辑：如果是骨架 N 原子，且该残基包含原子 H3 (AMBER标准N端会有H1, H2, H3)，则判定为 +1
    if name == 'N':
        # 获取同一残基内所有原子的名称集合
        sibling_names = {a.name.upper() for a in atom.residue.atoms}
        # 如果存在 H3，说明是质子化的 N-末端 (NH3 或 Proline NH2+)
        if 'H3' in sibling_names:
            return 1

    return 0

def find_ligand_resname(top_file):
    """自动识别配体"""
    struct = pmd.load_file(str(top_file))
    
    candidates = []
    for res in struct.residues:
        if res.name.upper() not in standard_residues:
            if res.name not in candidates:
                candidates.append(res.name)
    
    if not candidates:
        raise ValueError(f"在 {top_file} 中未发现任何潜在的配体残基！")
    
    # 优先选择常用名
    for priority in ['MOL', 'LIG', 'UNK']:
        if priority in candidates:
            return priority
            
    return candidates[0]

# --- 外部程序调用 (Sander/Cpptraj) ---

def run_cmd(cmd_list, cwd, desc):
    """通用命令执行器"""
    try:
        subprocess.run(
            cmd_list, check=True, cwd=cwd, 
            capture_output=True, text=True
        )
    except subprocess.CalledProcessError as e:
        error_msg = f"{desc} 失败 (Code {e.returncode})\nSTDERR: {e.stderr}"
        raise RuntimeError(error_msg)

def run_sander_optimization(top_file, input_coord, output_coord, n_threads=1):
    """执行 MD 优化流程"""
    top_file = Path(top_file).resolve()
    work_dir = Path(output_coord).parent
    prefix = Path(output_coord).stem
    
    exe = ["mpirun", "-np", str(n_threads), "sander.MPI"] if n_threads > 1 else ["sander"]
    
    # 简化的三步流程配置
    steps = [
        ("min1", output_coord.with_name(f"{prefix}_step1.rst"), 
         "&cntrl imin=1, maxcyc=100, ncyc=10, ntb=1, cut=10.0, ntpr=5, /"),
        ("quench", output_coord.with_name(f"{prefix}_step2.rst"), 
         "&cntrl imin=0, nstlim=1000, dt=0.002, ntx=1, irest=0, ntt=3, temp0=100.0, tempi=100.0, ntb=1, cut=10.0, /"),
        ("min2", output_coord, # 最后一步直接输出到目标文件
         "&cntrl imin=1, maxcyc=100, ncyc=10, drms=0.1, ntb=1, cut=10.0, /")
    ]
    
    curr_c = input_coord
    print(f"[*] 启动 Sander 优化 ({n_threads} 线程)...")
    
    for name, out_rst, content in steps:
        in_file = work_dir / f"sander_{name}.in"
        with open(in_file, 'w') as f: f.write(f"Step {name}\n{content}")
        
        cmd = exe + ["-O", "-i", str(in_file), "-p", str(top_file), "-c", str(curr_c), "-r", str(out_rst)]
        run_cmd(cmd, work_dir, f"Sander-{name}")
        curr_c = out_rst # 更新下一轮输入
        in_file.unlink() # 清理

def run_cpptraj_center(top_file, traj_file, output_file, ligand_resname):
    """Cpptraj 居中处理"""
    work_dir = Path(output_file).parent
    in_file = work_dir / "center.in"
    
    # 自动判断输出格式
    ext = Path(output_file).suffix
    fmt = "restart" if ext in ['.rst', '.nc'] else "pdb"
    
    content = f"""
    parm {top_file}
    trajin {traj_file}
    center :{ligand_resname} origin mass
    image origin center
    trajout {output_file} {fmt}
    run
    """
    with open(in_file, 'w') as f: f.write(content)
    run_cmd(["cpptraj", "-i", str(in_file)], work_dir, "Cpptraj-Center")
    in_file.unlink()

def _get_clean_element_symbol(atom):
    """
    辅助函数：根据原子序数或名称返回标准的元素符号。
    解决 AMBER 原子名 (CA, OW, HA) 在 ORCA 中识别错误的问题。
    """
    if atom.atomic_number > 0:
        # 优先使用原子序数: 6 -> C, 20 -> Ca
        return Element[atom.atomic_number]
    else:
        # 回退策略：从名字中去数字
        raw = ''.join(c for c in atom.name if not c.isdigit())
        # 手动修正典型 AMBER 命名
        if raw.upper() == "CA": return "C"  # Alpha Carbon -> Carbon
        if raw.upper() == "CB": return "C"
        if raw.upper() == "OW": return "O"  # Water Oxygen -> Oxygen
        if raw.upper() == "OH": return "O"
        if raw.upper() == "MW": return "H"  # Water dummy mass -> Hydrogen (or skip)
        return raw


def process_dry_system_and_export(top_file, coord_file, output_dir, pdb_frame_id):
    """
    核心逻辑：
    1. 使用 Pytraj 读取原始拓扑 (含水)
    2. 使用 Pytraj 根据 solvent_names 剔除溶剂并保存新拓扑
    3. 使用 ParMed 加载新拓扑并赋值不含水的坐标
    4. 导出所有格式 (全部为 Dry 状态)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 文件路径定义
    csv_path = output_dir / "dataframe.csv"
    droplet_MM_top_path = output_dir / f"{pdb_frame_id}_QMMM.prmtop"
    droplet_MM_cif_path = output_dir / f"{pdb_frame_id}_QMMM.cif"
    droplet_MM_xyz_path = output_dir / f"{pdb_frame_id}_QMMM.xyz"
    
    print(f"[*] 正在处理数据: {pdb_frame_id} (去除溶剂模式)")
    
    # === 修改开始: 使用 Pytraj 进行拓扑剥离 ===
    
    # 1. 使用 Pytraj 加载原始拓扑
    print(f"    -> [Pytraj] 加载原始拓扑: {top_file}")
    # pt.load_topology 仅加载拓扑信息
    pt_top = pt.load_topology(str(top_file))
    
    # 2. 构建 Mask 并剔除溶剂
    # 将 solvent_names 列表转换为 Amber Mask 格式，例如 ":WAT,Na+,Cl-"
    # Pytraj 的 strip 默认移除匹配 Mask 的原子
    solvent_mask = ":" + ",".join(solvent_names)
    print(f"    -> [Pytraj] 正在剔除溶剂，Mask: {solvent_mask}")
    
    # 执行剔除 (strip 会直接修改 pt_top 对象)
    pt_top.strip(solvent_mask)
    
    # 3. 保存去水后的 Dry 拓扑 (.prmtop)
    # 这步非常关键，因为后续 ParMed 需要加载一个只有溶质的拓扑文件
    print(f"    -> [Pytraj] 保存干复合物拓扑: {droplet_MM_top_path}")
    pt_top.save(str(droplet_MM_top_path))
    
    # 4. 重新加载为 ParMed 对象 (为了兼容后续的坐标赋值和CSV写入逻辑)
    # 此时 dry_struct 已经是去水后的结构了
    print(f"    -> [ParMed] 重新加载Dry拓扑用于后续处理...")
    dry_struct = pmd.load_file(str(droplet_MM_top_path))
    
    print(f"    -> 剔除溶剂后原子数: {len(dry_struct.atoms)}")

    # === 修改结束 ===

    # 5. 加载不含水的坐标并赋值
    print(f"    -> 加载坐标: {coord_file}")
    traj = pmd.load_file(str(coord_file))
    
    # 校验原子数量是否匹配
    if len(dry_struct.atoms) != len(traj.atoms):
        raise ValueError(f"原子数不匹配错误! \n"
                         f"剔除溶剂后的拓扑原子数: {len(dry_struct.atoms)}\n"
                         f"输入的PDB坐标原子数: {len(traj.atoms)}\n"
                         f"请检查 solvent_names 列表是否覆盖了拓扑中所有的溶剂类型。")
    
    # 修复 PDB 格式坐标赋值问题 (保留您提供的逻辑)
    if hasattr(traj, 'coordinates'):
        coords = traj.coordinates
        # 检查是否为单一结构 (N, 3) 还是轨迹列表 (Frames, N, 3)
        if isinstance(coords, list) or (isinstance(coords, np.ndarray) and len(coords.shape) == 3):
            # 如果是轨迹/列表，取第一帧
            dry_struct.coordinates = coords[0]
            print("    -> 检测到多帧/轨迹格式，取第0帧坐标。")
        else:
            # 如果是 PDB 读取的 Structure，直接赋值
            dry_struct.coordinates = coords
            print("    -> 检测到单帧/PDB格式，直接赋值坐标。")
    else:
         raise ValueError(f"无法从 {coord_file} 中读取 coordinates 属性")

    # 6. 写入 CSV (同时清洗 Element 列)
    print(f"[*] 写入 CSV: {csv_path}")
    headers = ["CX_PDB_ID", "PDB_AT", "PDB_RES", "X", "Y", "Z", "q", "FORMAL_Q", "ELEMENT"]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for i, atom in enumerate(dry_struct.atoms):
            # 假设外部有 _get_clean_element_symbol 和 get_amber_formal_charge 函数
            elem_symbol = _get_clean_element_symbol(atom)
            formal_q = get_amber_formal_charge(atom)
            writer.writerow([
                i + 1, atom.name, f"{atom.residue.name}{atom.residue.number}",
                f"{atom.xx:.3f}", f"{atom.xy:.3f}", f"{atom.xz:.3f}",
                f"{atom.charge:.4f}", formal_q, elem_symbol
            ])
            
    # 7. 生成 ORCA 专用的 XYZ 文件
    print(f"[*] 写入 ORCA XYZ: {droplet_MM_xyz_path}")
    n_atoms = len(dry_struct.atoms)
    with open(droplet_MM_xyz_path, 'w', encoding='utf-8') as f_xyz:
        f_xyz.write(f"{n_atoms}\n")
        f_xyz.write(f"Generated by Dry Script: {pdb_frame_id} (Implicit Solvent Ready)\n")
        
        for atom in dry_struct.atoms:
            elem_symbol = _get_clean_element_symbol(atom)
            # ORCA XYZ 格式: Element X Y Z
            f_xyz.write(f"{elem_symbol: <4} {atom.xx:12.6f} {atom.xy:12.6f} {atom.xz:12.6f}\n")

    # 8. 保存 CIF (Top已经在第3步保存过了)
    print("[*] 保存干复合物结构 (CIF)...")
    # 注意：prmtop已经在上面通过pt_top.save保存了，这里只需要保存cif
    # 如果 parmed 修改了坐标，这里保存 cif 会包含正确的坐标
    dry_struct.save(str(droplet_MM_cif_path), overwrite=True)
    
    # 为了保险起见，如果 parmed 加载后有任何属性变动，也可以重新保存一遍 prmtop
    # dry_struct.save(str(droplet_MM_top_path), overwrite=True)
    
    print(f"[+] 处理完成。最终保留原子数: {len(dry_struct.atoms)}")
    return {
        "csv": str(csv_path),
        "prmtop": str(droplet_MM_top_path),
        "cif": str(droplet_MM_cif_path),
        "xyz": str(droplet_MM_xyz_path), 
    }