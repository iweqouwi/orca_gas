import tarfile
import gzip
import shutil
import pytraj as pt
import os
from .h5_to_traj import create_topology


from pathlib import Path
from . import tools # 导入上面的 tools.py
from .h5_to_pdb import process_hdf5_to_pdb

def run_analysis_pipeline(
    input_dir, 
    pdb_frame_id="SYSTEM_0", 
    mapdir = '/ampha/tenant/fyust/private/user/houkun/Process_protein/orca_dry_MD/Maps/',
    datasetMD = "/ampha/tenant/fyust/private/user/houkun/Process_protein/orca_dry_MD/data/tiny.hdf5",
):
    """
    [接口函数] 执行完整的 MD 后处理管线。
    
    Args:
        input_dir (str): 包含 production.top.gz 和 production.rst 的目录路径
        pdb_id (str): 输出文件的前缀 ID
        water_cutoff (float): 液滴模型保留的水分子距离 (Angstrom)
        
    Returns:
        dict: 包含生成文件路径的字典
    """
    pdb_id = pdb_frame_id.split('_')[0]
    frame = int(pdb_frame_id.split('_')[1])
    work_dir = Path(input_dir).resolve()
    target_pdb_filename = pdb_id+'_'+str(frame)+'.pdb'
    # 1. 路径定义
    files = {
        "gz_top": work_dir / "production.top.gz",
        "top": work_dir / "production.top",
        "target_pdb": work_dir / target_pdb_filename,
    }

    print(f"\n=== 开始处理任务: {pdb_frame_id} ===")
    
    # 2. 准备拓扑
    tools.decompress_top(files["gz_top"], files["top"])
    
    # 3. 识别配体
    ligand_res = tools.find_ligand_resname(files["top"])
    print(f"[*] 识别配体: {ligand_res}")
    
    # 4. 获取相应的pdb文件作为坐标文件传入

    process_hdf5_to_pdb(
        struct=pdb_id.upper(),
        target_pdb_path=files["target_pdb"],
        datasetMD=datasetMD,
        frame=frame,
        mapdir=mapdir
    )

    result_paths = tools.process_dry_system_and_export(
        top_file=files["top"],
        coord_file=files["target_pdb"],
        output_dir=work_dir,
        pdb_frame_id=pdb_frame_id
    )
    return (ligand_res, result_paths)