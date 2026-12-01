from ultralytics import YOLO

def resume_custom_yolo():
    # השלב הקריטי: אנחנו לא טוענים מודל בסיס, אלא את השמירה האחרונה שלך!
    # ודא שהנתיב תואם לשם התיקייה שבה רץ האימון המקורי אתמול
    model = YOLO('runs/detect/dangerous_items_v2/weights/last.pt') 

    print("ממשיך את האימון מאפוק 15...")
    
    # פקודת ההמשך. אי אפשר לשנות פה הגדרות כמו batch או imgsz, 
    # המערכת שואבת אותן אוטומטית מהאימון שנעצר.
    results = model.train(resume=True)

if __name__ == '__main__':
    resume_custom_yolo()