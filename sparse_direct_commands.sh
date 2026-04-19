conda activate uav_tp

# Sparse-direct: 1-epoch smoke test on scene1
python -u lbebm3D.py \
  --sparse_direct_mode \
  --dataset_name 3Dscene1 \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1_smoke.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --num_epochs 1 \
  | tee run_logs/sparse_direct_scene1_smoke.log

# Sparse-direct: full training from scratch on scene1
python -u lbebm3D.py \
  --sparse_direct_mode \
  --dataset_name 3Dscene1 \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  | tee run_logs/sparse_direct_scene1_train.log

# Sparse-direct: initialize from dense scene1 backbone and train only sparse past encoder
python -u lbebm3D.py \
  --sparse_direct_mode \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1_freeze_head.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --sparse_direct_freeze_future_head \
  | tee run_logs/sparse_direct_scene1_freeze_head_train.log

# Sparse-direct: test scene1 model on scene1 with dense and legacy sparse-direct comparison
python -u lbebm3D.py \
  --test_mode \
  --sparse_direct_mode \
  --dataset_name 3Dscene1 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  | tee run_logs/sparse_direct_scene1_test.log

# Sparse-direct: cross-scene test, scene1 sparse-direct model on scene2
python -u lbebm3D.py \
  --test_mode \
  --sparse_direct_mode \
  --dataset_name 3Dscene2 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  | tee run_logs/sparse_direct_scene2_test.log

# Sparse-direct: cross-scene test, scene1 sparse-direct model on scene5
python -u lbebm3D.py \
  --test_mode \
  --sparse_direct_mode \
  --dataset_name 3Dscene5 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  | tee run_logs/sparse_direct_scene5_test.log

# vis
python visualize_sparse_pipeline.py \
  --sparse_direct_mode \
  --trajectory_file ./dataset/3Dscene1/test/3D_scene01_test01.txt \
  --agent_id 2 \
  --model_path ./saved_models/lbebm3D_scene1.pt \
  --sparse_direct_model_path ./saved_models/sparse_direct_scene1.pt \
  --device 0 \
  --lstm_layers 1 \
  --state_layers 3 \
  --n_values 20 \
  --max_frames_to_record 120 \
  --viz_output_dir ./output/viz_sparse_direct_agent2

