import sys
import traceback
import os
import argparse
import shutil
import tempfile
import time
import random
import json
from typing import Dict, Any
from pathlib import Path
import parmed as pmd # 需要导入 parmed
from md_processor import run_analysis_pipeline
# 导入自定义模块
from cut_protein import run_cut_protein_parmed 
from create_est_inp import make_monomers
# from cap import run_cap # 放弃 cap 步骤
from write_out_files import write_orca_file
from cluster import cluster_frames_misato

def copy_inputs_to_local(source_dir: Path, target_dir: Path):
    if not source_dir.exists():
        raise FileNotFoundError(f"源目录不存在: {source_dir}")
    for item in source_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, target_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, target_dir / item.name, dirs_exist_ok=True)

def process_single_directory(work_dir: str, config: Dict[str, Any], output_dir: Path = None, md_threads: int = 1, n_clusters: int = 3):
    # 保存当前工作目录和标准输出/错误流
    original_cwd = os.getcwd()
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    # 保存源目录路径
    source_path = Path(work_dir).resolve()    
    
    # 获取要处理的蛋白质id名称(小写)
    pdb_id = source_path.name

    # 聚类抽帧
    try:
        best_frames, _ = cluster_frames_misato(config.get('datasetMD',None), pdb_id.upper(), n_clusters=n_clusters)
    except Exception as e:
        print(f"[Error] {source_path.name} 聚类抽帧失败: {e}")
        return False, f"{work_dir} Cluster Failed: {e}"

    processed_count = 0
    errors = []

    for frame in best_frames:   
        log_file_obj = None
        local_work_path = None
        
        try:
            local_scratch_root = os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/tmp")) # 使用SLURM环境变量指定的临时目录（占用节点本地存储）
            # local_scratch_root = Path('./').resolve()  # 使用当前目录作为本地暂存盘根目录
            local_work_dir_name = f"job_{source_path.name}_{frame}_{random.randint(1000,9999)}"
            local_work_path = Path(local_scratch_root) / local_work_dir_name
            local_work_path.mkdir(parents=True, exist_ok=True)
            copy_inputs_to_local(source_path, local_work_path)
            print(f"[{source_path.name}] Frame {frame} 输入文件已复制到本地暂存盘: {local_work_path}")
            pdb_frame_id = f"{pdb_id}_{frame}"

            #确定要传送文件的目标目录
            if output_dir:
                final_dest_path = output_dir / pdb_frame_id
            else:
                final_dest_path = source_path

            # 切换到对应的(集群)本地工作目录
            os.chdir(local_work_path)
            
            log_file_path = local_work_path / "log.out"
            log_file_obj = open(log_file_path, 'w', buffering=1)
            sys.stdout = log_file_obj
            sys.stderr = log_file_obj 
            
            print(f"作业运行节点: {os.uname().nodename}")
            print(f"=== 开始计算任务 (ORCA QM/MM 模式) Frame: {frame} ===")
            
            # --- 1. 预处理 (Sander/Cpptraj) ---
            ligand_residue_name,_ = run_analysis_pipeline(str(local_work_path), pdb_frame_id = pdb_frame_id, mapdir = config.get('mapdir','Maps/'), datasetMD = config.get('datasetMD',None))
            
            # --- 2. 定义 QM 区域 (Cut) ---
            # 这一步生成 pre-dictionary.dat，包含 QM 原子索引 (1-based)
            # 注意：不再运行 run_cap，因为 ORCA 内部会处理 Link Atom
            run_cut_protein_parmed(cutoff=5.0, ligand_residue_name=ligand_residue_name, pdb_frame_id = pdb_frame_id,QM_mode = config.get('QM_mode',0))
            
            # --- 3. 准备电荷计算所需文件 ---
            # 将 pre-dictionary.dat 复制为 with_HL.dat，以便 make_monomers 读取
            # (因为 make_monomers 设计时是读取 cap 后的 with_HL.dat，但我们现在只需要它来算 QM 电荷)
            if os.path.exists("pre-dictionary.dat"):
                shutil.copy("pre-dictionary.dat", "with_HL.dat")
            else:
                raise FileNotFoundError("未生成 pre-dictionary.dat，切割步骤可能失败")

            # --- 4. 计算 QM 区域总电荷 ---
            # 我们只关心返回的 total_charge。忽略 qm_atoms(坐标), mm_env(点电荷)
            # make_monomers 内部的逻辑是你验证过正确的
            print("[*] 正在计算 QM 区域总电荷...")
            _, total_charge, _, _ = make_monomers('Z2', ligand_residue_name, QM_mode = config.get('QM_mode',0))
            print(f"[+] 计算得到的 QM 区域总电荷: {total_charge}")

            # --- 5. 获取 QM 原子索引并转换格式 ---
            with open("with_HL.dat", 'r') as f:
                qmmm_dict = json.load(f)
            
            # 获取 1-based 索引并转换为 0-based (ORCA 要求)
            qm_indices_1based = qmmm_dict.get('QM', [])
            if not qm_indices_1based:
                raise ValueError("QM 区域原子列表为空！")
                
            qm_indices_0based = [int(i) - 1 for i in qm_indices_1based]
            
            # --- 7. 生成 ORCA 输入文件 ---
            # 修改：文件名加入 frame，防止循环中被覆盖
            cx_inp_filename = f'{source_path.name}_{frame}_{len(qm_indices_0based)}.inp'
            
            write_orca_file(
                qm_indices=qm_indices_0based,
                total_charge=total_charge,
                prmtop_path=f"{pdb_frame_id}_QMMM.prmtop",
                structure_path=f'{pdb_frame_id}_QMMM.xyz',  # 传入全体系 PDB
                ORCA_FILE_PATH=cx_inp_filename,
                method=config['method'],
                mem=config['mem'],
                nthreads=config['nthreads'],
                # 其他选项传递给 orca_options
                orca_options=config.get('orca_input_blocks', {}) 
            )
            print("=== 计算任务结束 ===")

            # 恢复标准输出以便处理回传和日志
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            if log_file_obj:
                log_file_obj.close()
                log_file_obj = None
            
            print(f"[{source_path.name}] Frame {frame} 计算完成，开始回传...")

            # --- 结果回传 (根据需要调整回传后缀) ---
            # 增加 .ORCAFF.prms 和 _full.pdb 回传以便调试
            transfer_suffixes = ['log.out', '.inp', '.ORCAFF.prms', 'QMMM.cif', 'QMMM.xyz', 'QMMM.pdb','QM.pdb','dry.pdb'] 
            
            final_dest_path.mkdir(parents=True, exist_ok=True)

            files_copied_count = 0
            for file_obj in local_work_path.iterdir():
                if file_obj.is_file():
                    should_copy = False
                    target_name = file_obj.name # 默认使用原文件名

                    for suffix in transfer_suffixes:
                        if file_obj.name.endswith(suffix):
                            should_copy = True
                            # 修改：如果是 log.out，添加 frame id 前缀防止覆盖
                            if file_obj.name == 'log.out':
                                target_name = f"{pdb_frame_id}.log"
                            break
                    
                    if should_copy:
                        try:
                            shutil.copy2(file_obj, final_dest_path / target_name)
                            files_copied_count += 1
                        except Exception as e:
                            print(f" [Error] 回传文件 {file_obj.name} 失败: {e}")

            processed_count += 1
        
        except Exception as e:
            # 异常处理：先恢复输出流，记录错误，然后 continue 继续下一个 frame
            if sys.stdout != original_stdout:
                sys.stdout = original_stdout
                sys.stderr = original_stderr
            if log_file_obj and not log_file_obj.closed:
                log_file_obj.close()
                log_file_obj = None
            
            error_msg = f"Frame {frame} 失败: {str(e)}"
            print(f"\n[Error] 处理目录 {source_path.name} 时失败: {error_msg}")
            traceback.print_exc()
            errors.append(error_msg)
            # 这里不能 return，而是 continue,因为要处理多帧数据
            continue
            
        finally:
            os.chdir(original_cwd)
            # 双重保险：恢复流
            if sys.stdout != original_stdout:
                sys.stdout = original_stdout
                sys.stderr = original_stderr
            if log_file_obj and not log_file_obj.closed:
                log_file_obj.close()
                
            if local_work_path and local_work_path.exists():
                try:
                    shutil.rmtree(local_work_path)
                except Exception:
                    pass

    # 循环结束后，根据处理情况返回
    if processed_count > 0:
        if errors:
            print(f"警告: 部分 frame 失败 ({len(errors)}/{len(best_frames)}).")
        return True, work_dir
    else:
        # 如果一个都没成功
        return False, f"{work_dir}: 所有 Frame 均失败或无 Frame. Errors: {errors}"

if __name__ == "__main__":
    options = {
        # 相应的一些额外文件路径配置
        'mapdir': '/ampha/tenant/fyust/private/user/houkun/Process_protein/orca_gas_MD/Maps',
        'datasetMD': '/ampha/tenant/fyust/private/user/houkun/data/MD.hdf5',
        # ORCA 计算参数
        'method': 'r2scan-3c',
        'mem': '4GB', 
        'nthreads': '16',
        'tmpPath': os.environ.get("SLURM_TMPDIR", '/tmp'),
        # QM区域模式，0表示默认的蛋白质+配体QM区域，1表示只包含QM蛋白质部分，2表示只包含QM配体部分
        'QM_mode':1,
        # 可以在这里添加额外的 ORCA 输入块，例如 SCF 控制
        'orca_input_blocks': {
             'scf': {'MaxIter': 50}
        }
    }

    parser = argparse.ArgumentParser(description="处理单个复合物文件夹 (ORCA QM/MM)")
    parser.add_argument("--dir", type=str,default="/ampha/tenant/fyust/private/user/houkun/Process_protein/parameter_restart_files_MD/1a1c",help="指定要处理的单个复合物文件夹路径")
    parser.add_argument("--output", type=str, default="orca_test", help="输出目录路径")
    parser.add_argument("--md_cpu", type=int, default=1, help="用于Sander MD模拟的CPU核心数")
    parser.add_argument("--n_clusters", type=int, default=3, help="每个轨迹聚成几类")
    args = parser.parse_args()
    
    output_path = Path(args.output).resolve() if args.output else None
    
    success, msg = process_single_directory(
        work_dir=args.dir,
        config=options,
        output_dir=output_path,
        md_threads=args.md_cpu,
        n_clusters=args.n_clusters
    )

    if success:
        sys.exit(0)
    else:
        sys.exit(1)