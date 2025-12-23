data_process:
	@.conda/bin/python3 calculate_descriptors.py
	@.conda/bin/python3 convert_shards_to_df.py
