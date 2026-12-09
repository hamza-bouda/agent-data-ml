import os 
from dotenv import load_dotenv

load_dotenv()
cle = os.getenv("DEEPSEEK_API_KEY")
print("cle troive : ", bool(cle))
print('modele : ', os.getenv("DEEPSEEk_MODEL"))