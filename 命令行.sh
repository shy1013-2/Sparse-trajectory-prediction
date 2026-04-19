conda activate uav_tp

可视化
python visualize_sparse_pipeline.py \
  --trajectory_file ./dataset/3Dscene1/test/3D_scene01_test01.txt \
  --agent_id 2 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_g3.pt \
  --state_layers 3 \
  --n_values 20 \
  --max_frames_to_record 120 \
  --viz_output_dir ./output/my_long_traj_viz_recon

v1
测试与评估
python -u lbebm3D_v1.py \
  --test_mode \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --sparse_eval_mode all \
  --sparse_baseline all \
  | tee run_logs/stage3_scene1_test.log

v2
训练
python -u lbebm3D.py \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_v2.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --fixed_sparse_val true \
  --sparse_val_seed 17

测试
python -u lbebm3D.py \
  --test_mode \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_v2.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --sparse_eval_mode all \
  --sparse_baseline all \
  --fixed_sparse_test true \
  --sparse_eval_seed 23

v3
训练
python -u lbebm3D.py \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_v3.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --fixed_sparse_val true \
  --sparse_val_seed 17 \
  --num_epochs 20 \
  | tee run_logs/stage2_scene1_sparse_adapter_v3_20ep.log

测试
python -u lbebm3D.py \
  --test_mode \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_v3.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --sparse_eval_mode all \
  --sparse_baseline all \
  --fixed_sparse_test true \
  --sparse_eval_seed 23 \
  | tee run_logs/stage3_scene1_test_v3.log

适配器训练
python -u lbebm3D.py \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_axisw_z4.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --adapter_recon_axis_weights 1 1 3

适配器测试
python -u lbebm3D.py \
  --test_mode \
  --use_sparse_adapter \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_axisw_z3.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --sparse_eval_mode all \
  --sparse_baseline all \
  | tee run_logs/test_axisw_z3_with_recon.log


可视化
python visualize_sparse_pipeline.py \
  --trajectory_file ./dataset/3Dscene5/test/3D_scene05_test01.txt \
  --agent_id 2 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --adapter_model_path ./saved_models/sparse_adapter_scene1_axisw_z3.pt \
  --state_layers 3 \
  --n_values 20 \
  --max_frames_to_record 120 \
  --viz_output_dir ./output/viz_axisw_z3_agent2_scence5

