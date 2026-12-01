from ultralytics import YOLO
import os

def train_custom_yolo():
    # שלב 1: טעינת מודל בסיס
    # שינינו ל-yolov8m.pt (Medium). הוא חכם בהרבה מה-Nano 
    # ויידע להבדיל בין החולצה שלך לסכין בזכות ה-5,000 תמונות.
    model = YOLO('yolov8s.pt') 

    print("מתחיל אימון מאסיבי על דאטה-סט הסכינים החדש...")
    
    # שלב 2: הפעלת פונקציית האימון
    results = model.train(
        data='data.yaml', # הנתיב לקובץ ה-YAML שסידרנו
        epochs=100,         # הגדלנו ל-100 כי יש הרבה מה ללמוד עכשיו
        imgsz=416,          
        batch=8,           # אם המחשב "נחנק", שים כאן 8
        device='mps',       # קריטי למק M2: משתמש ב-Metal Performance Shaders
        name='dangerous_items_v2', 
        
        # אוגמנטציות חזקות למניעת טעויות (Overfitting)
        mosaic=1.0,         # מערבב תמונות כדי למנוע בלבול עם הרקע
        mixup=0.1,          # עוזר להפרדה בין אובייקט לרקע
        degrees=15.0        # סיבובים קלים לזיהוי בכל זווית
    )

    print("האימון הסתיים! המשקלים החדשים מחכים לך בתיקיית runs/detect/dangerous_items_v2/weights/best.pt")

if __name__ == '__main__':
    train_custom_yolo()