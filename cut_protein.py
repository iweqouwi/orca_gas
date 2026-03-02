import parmed as pmd
import json
import os
from typing import List, Set

# QM区域模式，0表示默认的蛋白质+配体QM区域，1表示只包含QM蛋白质部分，2表示只包含QM配体部分
def run_cut_protein_parmed(cutoff: float, ligand_residue_name: str, pdb_frame_id: str, QM_mode: int = 0) -> int:
    """
    1. 基于距离选择初始 QM 残基。
    2. [新增] 剔除抗衡离子 (Counter Ions)，防止伪影。
    3. [新增] 强制检查二硫键完整性，避免切断 S-S 键。
    4. 调整骨架边界为 CA-C 键。
    5. [新增] 根据 QM_mode 动态提取 蛋白+配体(0) / 仅蛋白(1) / 仅配体(2)。
    """
    prmtop_file = f"{pdb_frame_id}_QMMM.prmtop"
    cif_file = f"{pdb_frame_id}_QMMM.cif"
    if not os.path.exists(prmtop_file):
        raise FileNotFoundError(f"未找到拓扑文件 {prmtop_file}")

    print(f"[Cut] 正在加载拓扑文件 {prmtop_file} 和坐标文件 {cif_file} ...")
    
    # 1. 载入拓扑和坐标
    struct = pmd.load_file(prmtop_file, xyz=cif_file)
    
    # 定义中心（配体）
    center_mask = f":{ligand_residue_name}"
    try:
        view = struct.view[center_mask]
    except Exception as e:
        raise ValueError(f"Mask {center_mask} 错误或未找到残基。Err: {e}")

    center_atoms = [a for a in view.atoms]
    if not center_atoms:
        raise ValueError(f"在结构中未找到配体残基: {ligand_residue_name}")

    # 获取配体的所有残基对象
    ligand_residues = set(atom.residue for atom in center_atoms)

    # 2. 根据 QM_mode 初步选择 QM 区域
    qm_residues = set()

    if QM_mode == 2:
        print("[Cut] 检测到 QM_mode=2: 仅提取配体区域。")
        qm_residues = ligand_residues.copy()
    else:
        print(f"[Cut] 正在根据 cutoff={cutoff}A 选择初始 QM 残基...")
        selection_mask = f"{center_mask}<:{cutoff}"
        initial_selection = struct.view[selection_mask]
        
        for atom in initial_selection.atoms:
            qm_residues.add(atom.residue)
            
        if QM_mode == 0:
            print("[Cut] 检测到 QM_mode=0: 保留蛋白质与配体区域。")
            qm_residues.update(ligand_residues)
        elif QM_mode == 1:
            print("[Cut] 检测到 QM_mode=1: 仅保留蛋白质区域（剔除配体）。")
            qm_residues.difference_update(ligand_residues)

    print(f"[Cut] 初始选中了 {len(qm_residues)} 个残基。")

    # =========================================================================
    # [新增步骤] 2.5 剔除抗衡离子 (Remove Counter Ions)
    # 目的：防止游离的 Na+, Cl-, Mg2+ 等进入 QM 区域导致静电伪影
    # =========================================================================
    print("[Cut] 正在清洗抗衡离子 (Cleaning Counter Ions)...")
    
    BLOCK_LIST_IONS = {
        'NA', 'NA+', 'SOD',  # 钠
        'CL', 'CL-', 'CLA',  # 氯
    }

    residues_to_remove = set()
    for res in qm_residues:
        res_name = res.name.upper().strip()
        if res_name in BLOCK_LIST_IONS:
            residues_to_remove.add(res)
    
    if residues_to_remove:
        print(f"  [Info] 检测到并移除 {len(residues_to_remove)} 个离子残基:")
        for r in residues_to_remove:
            print(f"      -> Remove {r.name} (Idx: {r.idx+1})")
        qm_residues.difference_update(residues_to_remove)
    else:
        print("  [Info] 未检测到抗衡离子。")

    # =========================================================================
    # 3. 完整性检查：强制包含二硫键 (S-S) 伙伴
    # =========================================================================
    print("[Cut] 正在检查二硫键完整性 (Check Disulfide Integrity)...")
    
    while True:
        added_new_residue = False
        for res in list(qm_residues):
            for atom in res.atoms:
                if atom.name == 'SG' and res.name.upper() in ['CYS', 'CYX', 'CYM']:
                    for partner in atom.bond_partners:
                        if partner.name == 'SG':
                            partner_res = partner.residue
                            if partner_res not in qm_residues:
                                # 【边界保护】防止二硫键把被 QM_mode 排除的残基重新拉回
                                if QM_mode == 1 and partner_res in ligand_residues:
                                    continue
                                if QM_mode == 2 and partner_res not in ligand_residues:
                                    continue
                                
                                print(f"  [Warning] 发现跨边界二硫键！")
                                print(f"  --> 强制拉入残基: {partner_res.name}:{partner_res.idx+1}")
                                qm_residues.add(partner_res)
                                added_new_residue = True
        
        if not added_new_residue:
            break

    # 3.1 构建 QM 原子集合
    qm_atom_set = set()
    for res in qm_residues:
        for atom in res.atoms:
            qm_atom_set.add(atom)

    # =========================================================================
    # 4. 调整边界：将切割位点从肽键(C-N)移动到 (CA-C)
    # =========================================================================
    print("[Cut] 正在调整蛋白质骨架切割位置 (Target: CA-C bond)...")
    
    atoms_to_remove = set()
    atoms_to_add = set()

    for atom in qm_atom_set:
        # C端处理: 移除 C 和 O (如果 N 在外部)
        if atom.name == 'C': 
            is_boundary = False
            for partner in atom.bond_partners:
                if partner.name == 'N' and partner not in qm_atom_set:
                    is_boundary = True
                    break
            
            if is_boundary:
                atoms_to_remove.add(atom)
                for partner in atom.bond_partners:
                    if partner.element_name == 'O' or partner.name.startswith('O'):
                        atoms_to_remove.add(partner)

        # N端处理: 拉入前一个残基的 C 和 O (如果 N 在内部且前一个C在外部)
        if atom.name == 'N':
            for partner in atom.bond_partners:
                if partner.name == 'C' and partner not in qm_atom_set:
                    # 【边界保护】确保不会拉入违背 QM_mode 设定的相邻原子
                    if QM_mode == 1 and partner.residue in ligand_residues: continue
                    if QM_mode == 2 and partner.residue not in ligand_residues: continue

                    atoms_to_add.add(partner) # C
                    for c_partner in partner.bond_partners:
                        if c_partner.name == 'O' or c_partner.element_name == 'O':
                            atoms_to_add.add(c_partner) # O

    if atoms_to_add:
        print(f"[Cut] N端扩展: 纳入 {len(atoms_to_add)} 个骨架原子。")
        qm_atom_set.update(atoms_to_add)
    
    if atoms_to_remove:
        print(f"[Cut] C端收缩: 移除 {len(atoms_to_remove)} 个骨架原子。")
        qm_atom_set.difference_update(atoms_to_remove)

    # =========================================================================

    # 5. 识别并打印边界
    boundary_bonds = []
    for atom in qm_atom_set:
        for bonded_atom in atom.bond_partners:
            if bonded_atom not in qm_atom_set:
                boundary_bonds.append((atom, bonded_atom))
                if atom.element_name == 'S' and bonded_atom.element_name == 'S':
                     print(f"[FATAL ERROR] 依然检测到 S-S 键切割！Atom {atom.idx} - {bonded_atom.idx}")

    print(f"[Cut] 最终 QM 区域包含 {len(qm_atom_set)} 个原子。")
    print(f"[Cut] 识别到 {len(boundary_bonds)} 处切断的化学键 (Link Atoms 将被添加于此)。")

    # 6. 生成 JSON
    bond_dict = {}
    qm_ids = sorted([a.idx + 1 for a in qm_atom_set])
    bond_dict['QM'] = qm_ids

    with open('pre-dictionary.dat', 'w') as f:
        json.dump(bond_dict, f, indent=2)

    # 7. 保存 PDB
    if qm_ids:
        qm_mask_str = "@" + ",".join(map(str, qm_ids))
        struct[qm_mask_str].save(f"{pdb_frame_id}_QM.pdb", overwrite=True)
    else:
        print("[Error] QM 区域为空！")

    return len(qm_ids)