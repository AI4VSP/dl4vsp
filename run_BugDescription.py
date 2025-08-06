# coding=utf-8
from main import main
from datetime import datetime

if __name__ == "__main__":

    start_time = datetime.now()
    formatted_time = start_time.strftime("%Y-%m-%d %H:%M:%S")
    print("开始时间:", formatted_time)

    model_name = "RobertaCNN"
    label_list = ["expoited&&unknown", "expoited&&known", "unexpoited"]  # 0--3
    # label_list = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]  # 0--3
    print("label nums: ", len(label_list))

    data_dir = "./Utils"
    output_dir = ".sst_output/"
    cache_dir = ".sst_cache/"
    log_dir = "../../tf-logs/"

    import args

    config = args.get_args(model_name, data_dir, output_dir, cache_dir, log_dir)

    main(config, config.save_name, label_list)
