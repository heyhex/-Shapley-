import os
import logging
from datetime import datetime
from typing import Optional, Dict

def setup_logger(name: str, data_dir: str, month: Optional[str] = None, model_type: str = "cnn") -> logging.Logger:
    os.makedirs("logs", exist_ok=True)
    logger_name = f"{model_type}_{data_dir}_{name}" + (f"_{month}" if month else "")
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    
    if logger.handlers:
        return logger
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    log_filename = f"logs/{model_type}_{data_dir}_{name}" + (f"_{month}" if month else "") + f"_{timestamp}.log"
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    print(f"日志将保存到: {log_filename}")
    logger.info(f"模型类型: {model_type.upper()}")
    logger.info(f"数据目录: {data_dir}")
    logger.info(f"数据集: {name}")
    if month:
        logger.info(f"月份: {month}")
    
    return logger

def log(state: Dict, message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] [SHAP Adversarial] {message}"
    print(log_message)
    if state.get('logger'):
        state['logger'].info(log_message)
    log_file = os.path.join(state['output_dir'], 'logs', 'shap_adversarial.log')
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(log_message + '\n')