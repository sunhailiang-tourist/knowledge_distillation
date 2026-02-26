from huggingface_hub import snapshot_download
import os


def download_teacher_model_from_huggingface(teacher_model_path: str):
    if not os.path.exists(teacher_model_path):
        snapshot_download(
            repo_id="Qwen/Qwen3-4B-Instruct-2507",
            local_dir=teacher_model_path,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print(f"老师模型已下载到{teacher_model_path}")
    else:
        print(f"老师模型已存在{teacher_model_path}")


def download_student_model_from_huggingface(student_model_path: str):
    if not os.path.exists(student_model_path):
        snapshot_download(
            repo_id="Qwen/Qwen2.5-0.5B-Instruct",
            local_dir=student_model_path,
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print(f"学生模型已下载到{student_model_path}")
    else:
        print(f"学生模型已存在{student_model_path}")
