from huggingface_hub import snapshot_download
snapshot_download("ByteDance/Ouro-1.4B", revision="574fa66cb8bf5abdc979642d01cf2b79b16bfab1", local_dir="/home/manager/A_liyanmin/Project/Loop transformer/independent-prototypes/model", max_workers=8)
