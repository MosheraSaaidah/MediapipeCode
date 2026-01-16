import cv2
import mediapipe as mp
import math
import time
import threading
import firebase_admin
from firebase_admin import credentials, firestore

# ============================================
#          FIREBASE INITIALIZATION
# ============================================
cred = credentials.Certificate("firebase_key.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# ============================================
#          CHAIR CONFIG
# ============================================
CHAIR_COLLECTION = "chairs"
CHAIR_DOC_ID = "chair_01"   # ✅ كرسي واحد
NOTIF_COLLECTION = "Notifications"

def get_active_user_id():
    """
    Reads chairs/chair_01 and returns currentUserId if active == True.
    """
    try:
        chair_doc = db.collection(CHAIR_COLLECTION).document(CHAIR_DOC_ID).get()
        data = chair_doc.to_dict() or {}

        # لازم تكوني عاملة بالموبايل:
        # { active: true, currentUserId: "uid" }
        if data.get("active") is True:
            uid = data.get("currentUserId")
            if uid and isinstance(uid, str) and uid.strip():
                return uid
        return None

    except Exception as e:
        print("❌ Error reading active user:", e)
        return None


def send_bad_posture(angle):
    # ✅ 1) اقرأ مين اليوزر الاكتيف
    active_uid = get_active_user_id()
    if not active_uid:
        print("⚠️ No active user on chair. Skipping notification.")
        return

    # ✅ 2) جهّز سبب الإشعار
    if angle > 0:
        reason_text = "Attention! Your neck is tilted to the LEFT"
    else:
        reason_text = "Attention! Your neck is tilted to the RIGHT"

    # ✅ 3) ابعث الإشعار ومعه userId
    db.collection(NOTIF_COLLECTION).add({
        "userId": active_uid,          # ✅ أهم سطر
        "chairId": CHAIR_DOC_ID,       # (اختياري بس ممتاز للتوثيق)
        "reason": reason_text,
        "read": False,
        "Timestamp": firestore.SERVER_TIMESTAMP
    })

    print("🔥 ALERT SENT 🔥 |", reason_text, "| userId:", active_uid)


# ============================================
#              POSE DETECTOR
# ============================================
class PoseDetector:
    def __init__(self):
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.results = None

    def findPose(self, img):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)

        if self.results and self.results.pose_landmarks:
            self.mpDraw.draw_landmarks(
                img,
                self.results.pose_landmarks,
                self.mpPose.POSE_CONNECTIONS
            )
        return img

    def findPosition(self, img):
        lmList = []
        if self.results and self.results.pose_landmarks:
            h, w, _ = img.shape
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
        return lmList


# ============================================
#       HEAD TILT ANGLE CALCULATION
# ============================================
def headTiltAngle(lmList, img):
    left_ear = lmList[7]
    right_ear = lmList[8]

    x1, y1 = left_ear[1], left_ear[2]
    x2, y2 = right_ear[1], right_ear[2]

    cv2.line(img, (x1, y1), (x2, y2), (0, 255, 255), 3)

    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))

    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180

    return angle


# ============================================
#                 MAIN LOOP
# ============================================
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)

    detector = PoseDetector()

    WAIT_TIME = 30  # seconds
    bad_posture_start = None
    last_alert_time = 0

    print_timer = time.time()

    while True:
        success, img = cap.read()
        if not success:
            print("❌ Camera read failed")
            break

        img = detector.findPose(img)
        lmList = detector.findPosition(img)

        if len(lmList) != 0:
            angle = headTiltAngle(lmList, img)

            if angle > 10:
                status = "Head Tilt LEFT"
                is_bad = True
            elif angle < -10:
                status = "Head Tilt RIGHT"
                is_bad = True
            else:
                status = "Head Straight"
                is_bad = False

            # ===============================
            # DEBUG (once per second)
            # ===============================
            if time.time() - print_timer >= 1:
                print("ANGLE:", int(angle), "| STATUS:", status)
                print_timer = time.time()

            current_time = time.time()

            # ===============================
            # BAD POSTURE LOGIC (REAL TIME)
            # ===============================
            if is_bad:
                if bad_posture_start is None:
                    bad_posture_start = current_time
                elif current_time - bad_posture_start >= WAIT_TIME:
                    if current_time - last_alert_time >= WAIT_TIME:
                        threading.Thread(
                            target=send_bad_posture,
                            args=(angle,),
                            daemon=True
                        ).start()
                        last_alert_time = current_time
                        bad_posture_start = current_time
            else:
                bad_posture_start = None

            # ===============================
            # UI
            # ===============================
            cv2.putText(img, f"Angle: {int(angle)}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(img, status, (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

        cv2.imshow("Smart Chair - Neck Monitor", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
