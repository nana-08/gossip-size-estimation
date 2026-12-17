/**
 * Tuning Pairwise Gossip for Robot Swarm Self-Counting
 * Loona Macabre, Nicolas Lobato-Dauzier, Anthony J. Genot, Leo Cazenille, Nathanaël Aubert-Kato, Nicolas Bredeche
 * 
 * Implementation of ADA on Pogobots.
 * 
 * Define PHOTO_START to start every robot by flashing a light on top of them. If undefined, robots will start directly after run or rc_start.
 * Define MOVE to enable movement (run and tumble)
 * Define SOURCE_INIT to automatically choose the source instead of manually. If undefined, you need to define manual_source_id with the id of a robot of your choice. To do so, connect the robot, make connect TTY=/dev/ttyUSBX, > robot_id
 */


#include "pogobot.h"
#include "time.h"


#define CODENAME "ADA"
#define HANDSHAKE_VER 1   // 0, 1 (mode hello when partner says hello), 2 (mode ack when partner says hello)


#define FQCY 60 // Hz

/**
 * PHOTO START
 */
#define PHOTO_START // start after a light signal, comment if no use
// #define PHOTO_STOP   // stop after a light signal
#define LIGHT_THRESHOLD 50  // to be determined experimentally

/**
 * MESSAGES AND HANDSHAKE PROTOCOL
 */
#define INFRARED_POWER 2 // 1,2,3
#define MAX_NB_OF_MSG 6 // max. number of messages per step which this robot can record

#define P_SEND 0.2f // probability to send a message

// msg sizes
#define HELLO_MSG_SIZE 28 // number of bytes. MANDATORY: must be consistant with message_template
#define ACK_MSG_SIZE 28
#define OK_MSG_SIZE 14

// msg types
#define HELLO 0
#define ACK 1
#define OK 2

// timeouts
#define T_MAX 50
#define ACK_TIMEOUT T_MAX
#define OK_TIMEOUT T_MAX

/**
 * DIFFUSION
 */
#define KAPPA 0.1f

/**
 * SOURCE INITIALIZATION
 */
// #define SOURCE_INIT  // comment if manual source init
#define manual_source_id 0x772c    //static 0x772c (138), mobile 0x4a2d (194)    // command robot_id on connected pogobot

/**
 * MOVEMENT
 */
// #define MOVE     // comment if no movement
// #define MOTOR_POWER 256     // comment if using memory power
#define TUMBLE_POWER 256   
#define TUMBLE_RATE 0.01f   // probability to tumble at each step: mean run = 1/TUMBLE_RATE steps, chose 0.01 to fit average handshake duration!!
#define MAX_TUMBLE_TIMESTEPS (FQCY*2)   // safety timeout if the target angle is never reached
#define PI  3.14159265359f
#define RUN 0
#define TUMBLE 1

#define DEBUG 0 // 0 only concentration logs, 1 communication debug, 2 movement debug, 3 source debug

/**
 * LED DISPLAY
 * LED_DIGITS:   estimation 1/concentration shown as digits (tens on HEAD, units on BACK)
 * LED_GRADIENT: HEAD only, blue (concentration 0) -> red (concentration 1), same colormap as the simulations
 */
#define LED_DIGITS 0
#define LED_GRADIENT 1
#define LED_MODE LED_GRADIENT
#define LED_MAX 255  // max LED intensity

// nevermind
#define NB_MSG_TO_SEND 100


#pragma pack(push)
#pragma pack(1)

typedef struct RawMessage {
    int robot_id; // uint16_t
	uint8_t msg_type;   // HELLO, ACK or OK
    int recipient_id; // -1 if HELLO
    int hello_msg_id;
	uint8_t probe_attempt;
    int partner_msg_id;	// if ACK: specify the id of the msg we are acknowledging. -1 otherwise
    float concentration_value;

    uint32_t source_number;
    uint16_t source_id;
} RawMessage;


typedef union message_template {
	uint8_t pogobot_message[HELLO_MSG_SIZE];
	RawMessage values;
} message;


typedef struct connecting_robot {
	int robot_id;
	int msg_id;
	int partner_msg_id;
    float concentration_value;

} connecting_robot;

#pragma pack(pop)



#define PRECISION 10000 // conversion float<->int (ex.: 100 is 2 decimals) -- note: when sending/receiving, payload is a list of *bytes*
#define NB_DIGIT nb_digits(PRECISION)
void send_message(uint8_t msg_type, int hello_msg_id, int recipient_id, int partner_msg_id, int my_id, uint8_t probe_attempt, float concentration_value, int source_id, int source_number);
int float_get_decimal_part ( float value );
int float_get_integer_part ( float value );
void float_get_decimal_part_string(float value, char *res);
void clear_connecting_neighbor(connecting_robot *robot);
int nb_digits( int power_of_ten );
int round_float(const float d);
void set_rgb_colors(float concentration);
void set_rgb_colors_gradient(float concentration);
float approx_log10(float x);


// number of digits of a power of ten (ex.: nb_digits(10000) = 4) -- power_of_ten can only be 1, 10, 100, 1000... etc
int nb_digits(int power_of_ten){
    int pw = 0;
    int i = 1;
    while (i < power_of_ten){
        pw++;
        i*=10;
    }

    return pw;
}

int round_float(const float d) 
{ 
	return (int) (d + 0.5f);
} 

int float_get_decimal_part ( float value )
{
	return (int)((value-(int)value)*PRECISION);
}

void float_get_decimal_part_string(float value, char *res){
    
    int dec_part = float_get_decimal_part(value);
    
    int j=10;
    res[NB_DIGIT] = '\0';
    for (int i=NB_DIGIT-1; i>=0 && j<=PRECISION; i--){
        res[i] = (char)((int)((dec_part%j)/(j/10))) + '0';
        j*=10;
    }
}

int float_get_integer_part ( float value )
{
	return (int)value;
}

// log10 for x >= 1 (no libm on the robot): range reduction + atanh series, error ~1e-5
float approx_log10(float x){
	int k = 0;
	while (x >= 2.0f){
		x *= 0.5f;
		k++;
	}
	float y = (x - 1.0f) / (x + 1.0f);
	float y2 = y*y;
	float ln = 2.0f*y*(1.0f + y2/3.0f + y2*y2/5.0f + y2*y2*y2/7.0f);
	return (ln + k*0.69314718f) * 0.43429448f;
}

void set_rgb_colors_gradient(float concentration){
	// HEAD only: blue -> cyan -> green -> yellow -> orange -> red
	// same mapping as rgb_color() in simulations/python_swarm_simulation/sim_diffusion.py
	if (concentration < 0.0f) concentration = 0.0f;
	if (concentration > 1.0f) concentration = 1.0f;

	float v = approx_log10(1.0f + 50.0f*concentration);
	float r = 0.0f, g = 0.0f, b = 0.0f;

	if (v < 0.2f){			// blue -> cyan
		g = v / 0.2f;
		b = 1.0f;
	} else if (v < 0.4f){	// cyan -> green
		g = 1.0f;
		b = 1.0f - (v - 0.2f) / 0.2f;
	} else if (v < 0.6f){	// green -> yellow
		r = (v - 0.4f) / 0.2f;
		g = 1.0f;
	} else if (v < 0.8f){	// yellow -> orange
		r = 1.0f;
		g = 1.0f - (v - 0.6f) / 0.2f;
	} else {				// red
		r = 1.0f;
	}

	pogobot_led_setColors(round_float(r*LED_MAX), round_float(g*LED_MAX), round_float(b*LED_MAX), 0);
	pogobot_led_setColors(0, 0, 0, 0);
}

void set_rgb_colors(float concentration){
#if LED_MODE == LED_GRADIENT
	set_rgb_colors_gradient(concentration);
#else
	// concentration is between 0 and 1
	// goal: convert the estimation 1/concentration into rgb colors
	// tens: HEAD (LED 3), units: BACK (LED 0)
	// digit -> color: 0 black, 1 red, 2 magenta, 3 baby pink, 4 orange,
	//                 5 yellow, 6 green, 7 mint, 8 cyan, 9 baby blue
	// HEAD is blue when the estimation is >= 100
	static const uint8_t palette[10][3] = {
		{ 0,  0,  0},	// 0 black
		{25,  0,  0},	// 1 red
		{25,  0, 25},	// 2 magenta
		{12,  3, 12},	// 3 baby pink
		{25,  6,  0},	// 4 orange
		{12,  6,  0},	// 5 yellow
		{ 0, 25,  0},	// 6 green
		{ 6, 25,  6},	// 7 mint
		{ 0, 25, 25},	// 8 cyan
		{ 6,  6, 25},	// 9 baby blue
	};
	static const uint8_t blue[3] = {0, 0, 25};

	// no meaningful estimation yet (concentration 0 => 1/0) or estimation >= 100:
	// avoid the float->int overflow (undefined behaviour) and out-of-bounds palette access
	if (concentration < 0.01f) {
		pogobot_led_setColors(blue[0], blue[1], blue[2], 3);
		pogobot_led_setColors(0, 0, 0, 0);
		return;
	}

	int estimation = round_float(1.0f/concentration);
	const uint8_t *unit_color = palette[estimation % 10];
	const uint8_t *ten_color  = (estimation >= 100) ? blue : palette[estimation / 10];

	pogobot_led_setColors(ten_color[0], ten_color[1], ten_color[2], 3);
	pogobot_led_setColors(unit_color[0], unit_color[1], unit_color[2], 0);
#endif
}

void send_message(uint8_t msg_type, int hello_msg_id, int recipient_id, int partner_msg_id, int my_id, uint8_t probe_attempt, float concentration_value, int source_id, int source_number)
{
	message my_message;
	int msg_size = HELLO_MSG_SIZE;
	if (msg_type == ACK)
		msg_size = ACK_MSG_SIZE;
	if (msg_type == OK)
		msg_size = OK_MSG_SIZE;


    my_message.values.robot_id = my_id;
	my_message.values.msg_type = msg_type;	// HELLO, ACK or OK
    my_message.values.source_id = source_id;
    my_message.values.source_number = source_number;
	my_message.values.recipient_id = recipient_id;
	my_message.values.hello_msg_id = hello_msg_id;
	my_message.values.partner_msg_id = partner_msg_id;
	my_message.values.probe_attempt = probe_attempt;

    my_message.values.concentration_value = concentration_value;


	uint8_t data[msg_size]; // message template	

	for ( int i = 0 ; i < msg_size ; i++ ){
		data[i] = my_message.pogobot_message[i];
	}

	pogobot_infrared_sendShortMessage_omni( (uint8_t *)( data ), msg_size );

	pogobot_led_setColors( rand()%25, rand()%25, rand()%25, 2);
}

void clear_connecting_neighbor(connecting_robot *robot){
	robot->robot_id = -1;
	robot->msg_id = 0;
    robot->partner_msg_id = 0;
    robot->concentration_value = 0.0f;
}



int main(void){

    // * init (mandatory)
    pogobot_init();
    srand( pogobot_helper_getRandSeed() );
    pogobot_infrared_set_power(INFRARED_POWER);


    /**
     * ROBOT GLOBAL DATA
     */
	int my_id = pogobot_helper_getid();

    // source init
    uint32_t source_number = rand();
    uint16_t source_id = my_id;

    // tick handling
    time_reference_t mystopwatch;
    int timestep = 0;

    // messages
    int hello_msg_id = 0;
    message received_message;

    // handshake
	connecting_robot my_partner;
    clear_connecting_neighbor(&(my_partner));

	int sending_HELLO = 1;
    int sending_ACK = 0;
    int sending_OK = 0;

    int msg_wait_step = 0;   // can be reset anytime

    int effective_msg_count = 0;

    // diffusion
    float concentration_value; 
#ifndef SOURCE_INIT
    concentration_value = 0.0;
    if (my_id == manual_source_id)
        concentration_value = 1.0;
#else
    concentration_value = 1.0;
#endif
    
    // MOVEMENT
#ifdef MOVE
    int mov_timestep = 0;
    uint8_t dirRLB[3];
    pogobot_motor_dir_mem_get(dirRLB);
    if (DEBUG == 2)
        printf("mem dir : %d %d\n", dirRLB[0], dirRLB[1]);
    uint16_t powerRLB[3];
#ifndef MOTOR_POWER
    if (pogobot_motor_power_mem_get(powerRLB) != 0){ 
        printf("[ERROR] no calibrated motor powers in memory (run wheel_calibration)\n");
        printf("[ABORT]\n");
        pogobot_led_setColors(128,128,128,0); // error code: stopped.
        return -1;
    }
#else
    powerRLB[0] = MOTOR_POWER;
    powerRLB[1] = MOTOR_POWER;
    powerRLB[2] = 0;
#endif
    int moving_phase = RUN;
    float tumble_target = 0.0f;  // rad
    float tumble_angle = 0.0f;   // rad, integrated from gyro
    pogobot_motor_dir_set(motorR, dirRLB[0]);
    pogobot_motor_dir_set(motorL, dirRLB[1]);
    float acc[3], gyro[3];
#endif


    char dec_part[NB_DIGIT+1];

    if ( HELLO_MSG_SIZE != sizeof(received_message.values))
	{
		printf("[ERROR] !!!!!!!!!!!!!!!!!!!!!! HELLO_MSG_SIZE (%d) and message structure (%d) are NOT CONSISTANT !!!!\n", HELLO_MSG_SIZE, sizeof(received_message.values));
		printf("[ABORT]\n");
        pogobot_led_setColors(128,128,128,0); // error code: stopped.
		return -1;
	}


    int16_t last_data_b;
    int16_t last_data_fl;
    int16_t last_data_fr;
    /**
     * STARTING SIMULTANEOUSLY WITH FLASH LIGHT
    */
#ifdef PHOTO_START
    pogobot_led_setColor(0,0,8);

    last_data_b = pogobot_photosensors_read(0);
    last_data_fl = pogobot_photosensors_read(1);
    last_data_fr = pogobot_photosensors_read(2);

    while (1){

        /**
         * Read photo sensors
        */
        int16_t data_b = pogobot_photosensors_read(0);
        int16_t data_fl = pogobot_photosensors_read(1);
        int16_t data_fr = pogobot_photosensors_read(2);

        // stopping if the difference between the last value and the current value is more than the threshold
        int16_t avg_light_diff = ((data_b - last_data_b) + (data_fl - last_data_fl) + (data_fr - last_data_fr))/3;  // positive if data > last_data, i.e more light than before
        if (avg_light_diff >= LIGHT_THRESHOLD)
            break;


        last_data_b = data_b;
        last_data_fl = data_fl;
        last_data_fr = data_fr;
        
    }

    pogobot_led_setColor(0,0,0);

    msleep(5000);
#endif

    last_data_b = pogobot_photosensors_read(0);
    last_data_fl = pogobot_photosensors_read(1);
    last_data_fr = pogobot_photosensors_read(2);

#ifdef MOVE
    // start in RUN phase: power the motors now (after the photo start, so robots don't move while waiting)
    pogobot_motor_power_set(motorR, powerRLB[0]);
    pogobot_motor_power_set(motorL, powerRLB[1]);
#endif


    /**
     *
     * MAIN LOOP
     * 
    */

    while (1) {

        pogobot_stopwatch_reset( &mystopwatch );
			
#ifdef PHOTO_STOP
        int16_t data_b = pogobot_photosensors_read(0);
        int16_t data_fl = pogobot_photosensors_read(1);
        int16_t data_fr = pogobot_photosensors_read(2);

        // stopping if the difference between the last value and the current value is more than the threshold
        int16_t avg_light_diff = ((data_b - last_data_b) + (data_fl - last_data_fl) + (data_fr - last_data_fr))/3;
        if (avg_light_diff >= LIGHT_THRESHOLD){
            #ifdef MOVE
                pogobot_motor_power_set(motorL, 0);
                pogobot_motor_power_set(motorR, 0);
            #endif
            break;
        }

        last_data_b = data_b;
        last_data_fl = data_fl;
        last_data_fr = data_fr;
#endif

        // MOVE
#ifdef MOVE
        if (moving_phase == RUN) {
            if (rand() < TUMBLE_RATE * RAND_MAX){
                moving_phase = TUMBLE;

                // draw random target angle in [0, pi]
                tumble_target = ((float)rand() / RAND_MAX) * PI;
                tumble_angle = 0.0f;

                // pivot in place: one motor reversed
                int reverse_motor = rand()%2;
                int powerR = TUMBLE_POWER;
                int powerL = TUMBLE_POWER;
                pogobot_motor_dir_set(reverse_motor, 1-dirRLB[reverse_motor]);
                pogobot_motor_dir_set(1-reverse_motor, dirRLB[1-reverse_motor]);
                pogobot_motor_power_set(motorR, powerR);
                pogobot_motor_power_set(motorL, powerL);

                mov_timestep = 0;

                if (DEBUG == 2)
                    printf("phase: RUN -> TUMBLE\n\tmotor dir: %ld\n\tmotor power: %d %d\n", pogobot_motor_dir_current_status(), powerR, powerL);
            }
        } else {
            // has the goal tumble angle been reached?
            pogobot_imu_read(acc, gyro);
            tumble_angle += (gyro[2] >= 0 ? gyro[2] : -gyro[2]) / FQCY;
            int tumble_done = (tumble_angle >= tumble_target);
            if (tumble_done || mov_timestep >= MAX_TUMBLE_TIMESTEPS){
                moving_phase = RUN;

                // always forward
                int powerR = powerRLB[0];
                int powerL = powerRLB[1];
                pogobot_motor_dir_set(motorR, dirRLB[0]);
                pogobot_motor_dir_set(motorL, dirRLB[1]);
                pogobot_motor_power_set(motorR, powerR);
                pogobot_motor_power_set(motorL, powerL);

                mov_timestep = 0;

                if (DEBUG == 2)
                    printf("phase: TUMBLE -> RUN\n\tmotor dir: %ld\n\tmotor power: %d %d\n", pogobot_motor_dir_current_status(), powerR, powerL);
            }
        }

        mov_timestep++;
#endif

        int communication_established = 0;


        set_rgb_colors(concentration_value);


        // *
        // * SENDING
        // *

        // *
        // * 3 SENDING STATES:
        // * - no handshaking robot => flooding a value. msg_type = HELLO, sending_HELLO = 1, my_partner.robot_id = -1
        // * - handshaking with a robot whom i have not sent a value to yet => sending ACK + my value back to my_partner.robot_id: sending_ACK = 1
        // * - handshaking with a robot whom i have not sent an OK to yet => sending an OK to my_partner.robot_id: sending_OK = 1
        // *

        int send = (rand()%100 < P_SEND*100);  // percentage

        if (sending_HELLO){   
            if (send){
                send_message(HELLO, hello_msg_id, -1, -1, my_id, 0, concentration_value, source_id, source_number);

                if (DEBUG%2){
                    printf("[%d] sent HELLO %d\n", my_id, hello_msg_id);
                }
            }
        } 

        if (sending_ACK){   
            if (send){
                send_message(ACK, hello_msg_id, my_partner.robot_id, my_partner.partner_msg_id, my_id, 0, concentration_value, source_id, source_number);

                if (DEBUG%2){
                    printf("[%d] sent ACK to %d, %d\n", my_id, my_partner.robot_id, my_partner.partner_msg_id);
                }
            }
        }

        if (sending_OK){    
            if (send){
                send_message(OK, hello_msg_id, my_partner.robot_id, -1, my_id, 0, concentration_value, source_id, source_number);

                if (DEBUG%2){
                    printf("[%d] sent OK %d, %d\n", my_id, my_partner.robot_id, hello_msg_id);
                }
            }
        }

        



        // *
        // * READING
        // *
        
        pogobot_infrared_update();

        if ( ( HANDSHAKE_VER > 0 ) || !(sending_OK) ) // read FIFO buffer - any message(s)?
        {
            int nb_msg = 0;

            // read messages. Some upper limits apply (first come first serve basis)
            while ( pogobot_infrared_message_available() && nb_msg < MAX_NB_OF_MSG )
            {

                message_t mr; // IMPORTANT: uses uint8 !!
                pogobot_infrared_recover_next_message( &mr );

                // ignoring incorrect messages
                if (mr.header.payload_length > HELLO_MSG_SIZE && mr.header.payload_length > ACK_MSG_SIZE && mr.header.payload_length > OK_MSG_SIZE)
                    continue;

                nb_msg = nb_msg + 1;

                for ( int i = 0 ; i != mr.header.payload_length ; i++ ) // load message
                    received_message.pogobot_message[i] = mr.payload[i];

                int sender_id = received_message.values.robot_id;

                // already establishing connection with someone else => ignoring
                if ((my_partner.robot_id != -1 && my_partner.robot_id != sender_id))
                    continue;


                if (DEBUG%2 && (received_message.values.recipient_id == my_id || received_message.values.recipient_id == -1)){
                    printf("[%d] received msg_type=%d, sender_id=%d, recipient_id=%d, hello_msg_id=%d, partner_msg_id=%d, source_id=%d, source_number=%ld\n", my_id, received_message.values.msg_type, sender_id, received_message.values.recipient_id, received_message.values.hello_msg_id, received_message.values.partner_msg_id, received_message.values.source_id, received_message.values.source_number);
                }



                /**
                 * 
                 * PROCESSING DEPENDING ON MSG TYPE
                 * 
                */
                // options:
                // 1) i receive a HELLO msg -> set my state to ACK 
                // 2) i receive an ACK -> check validity, if correct set my state to OK
                // 3) i receive an OK -> communication established

                // reading the messages only if i am interested
                if (sending_HELLO){
                    if (received_message.values.msg_type == HELLO){
                        // I RECEIVED A VALUE FROM THIS neighbor, I WILL SEND BACK ACK

                        // ------------------- VALID MESSAGE -------------------

                        if (my_partner.robot_id == -1)
                            my_partner.robot_id = sender_id;

#ifdef SOURCE_INIT
                        uint32_t new_source_number = received_message.values.source_number;
                        uint16_t new_source_id = received_message.values.source_id;
                        
                        if (new_source_id == source_id)
                            my_partner.concentration_value = received_message.values.concentration_value;
                        else {
                            if (new_source_number < source_number || (new_source_number == source_number && new_source_id > source_id)){ // in case of conflict: take the highest robot id
                                source_number = new_source_number;
                                source_id = new_source_id;
                                if (DEBUG == 3)
                                    printf("---- UPDATE: New source = %d, %ld\n", source_id, source_number);
                                concentration_value = 0.0;  // reinitialize with the right source
                                my_partner.concentration_value = received_message.values.concentration_value;
                            } else 
                                my_partner.concentration_value = 0.0;   // my partner reinitializes
                            }
#else
                        my_partner.concentration_value = received_message.values.concentration_value;
#endif

                        my_partner.partner_msg_id = received_message.values.hello_msg_id;
                        sending_ACK = 1;
                        sending_OK = 0;
                        sending_HELLO = 0;
                        msg_wait_step = 0;

                        
                        break;

                    }

                    if (received_message.values.msg_type == ACK && received_message.values.recipient_id == my_id && received_message.values.partner_msg_id == hello_msg_id) {
                        // I RECEIVED AN ACK FROM THIS neighbor, I WILL SEND BACK OK

                        // ------------------- VALID MESSAGE -------------------

                        // not establishing a connection with anyone yet => updating my_partner
                        my_partner.robot_id = sender_id;

#ifdef SOURCE_INIT
                        uint32_t new_source_number = received_message.values.source_number;
                        uint16_t new_source_id = received_message.values.source_id;
                        
                        if (new_source_id == source_id)
                            my_partner.concentration_value = received_message.values.concentration_value;
                        else {
                            if (new_source_number < source_number || (new_source_number == source_number && new_source_id > source_id)){ // in case of conflict: take the highest robot id
                                source_number = new_source_number;
                                source_id = new_source_id;
                                if (DEBUG == 3)
                                    printf("---- UPDATE: New source = %d, %ld\n", source_id, source_number);
                                concentration_value = 0.0;  // reinitialize with the right source
                                my_partner.concentration_value = received_message.values.concentration_value;
                            } else 
                                my_partner.concentration_value = 0.0;   // my partner reinitializes
                            }
#else
                        my_partner.concentration_value = received_message.values.concentration_value;
#endif

                        my_partner.partner_msg_id = received_message.values.hello_msg_id;
                        sending_OK = 1;
                        sending_HELLO = 0;
                        sending_ACK = 0;
                        msg_wait_step = 0;


                        break;
                    }
                }


                if (sending_ACK){
                    if (received_message.values.msg_type == OK && received_message.values.recipient_id == my_id && received_message.values.hello_msg_id == my_partner.partner_msg_id){
                        // I RECEIVED AN OK FROM THIS neighbor 

                        // ------------------- VALID MESSAGE -------------------

                        communication_established = 1;

                        break;
                    } 

                    if (received_message.values.msg_type == ACK && sender_id == my_partner.robot_id && received_message.values.recipient_id == my_id && received_message.values.partner_msg_id == hello_msg_id) {
                        // I RECEIVED AN ACK FROM THIS neighbor, I WILL SEND BACK OK

                        // ------------------- VALID MESSAGE -------------------                    
                        sending_OK = 1;
                        sending_HELLO = 0;
                        sending_ACK = 0;
                        msg_wait_step = 0;


                        break;
                    }
                    
                }


                if (sending_OK){
                    if (received_message.values.msg_type == HELLO){
                        // I RECEIVED A HELLO FROM THIS neighbor: THEY FINISHED THE CONNECTION

                        // ------------------- VALID MESSAGE -------------------

                        communication_established = 1;

                        break;
                    } 
                }
                    
            }
        }

        pogobot_infrared_clear_message_queue();

        msg_wait_step++;


        if (sending_OK && msg_wait_step == OK_TIMEOUT){
            communication_established = 1;
        }


        // *
        // * TREATMENT
        // *

        int finish_connection = 0;
        if (communication_established){

            float delta_concentration = KAPPA * ( my_partner.concentration_value - concentration_value );
            concentration_value += delta_concentration;

            effective_msg_count++;

            finish_connection = 1;
              
        } else {

            if (sending_ACK && msg_wait_step == ACK_TIMEOUT)
                finish_connection = 1;
        }


        if (finish_connection){
            hello_msg_id++;
            if (HANDSHAKE_VER == 2 && sending_OK && msg_wait_step < OK_TIMEOUT){   // V1.2 -- detection of HELLO -> replying ACK
                sending_HELLO = 0;
                sending_ACK = 1;
                my_partner.partner_msg_id = received_message.values.hello_msg_id;
                my_partner.concentration_value = received_message.values.concentration_value;
            } else {
                clear_connecting_neighbor(&(my_partner));
                sending_HELLO = 1;
                sending_ACK = 0;
            }

            msg_wait_step = 0;
            sending_OK = 0;
        }




        float_get_decimal_part_string(concentration_value, dec_part);
        if (!DEBUG)
            printf("%d,%d.%s,%d,%d\n", my_id, float_get_integer_part(concentration_value), dec_part, timestep, effective_msg_count);

        timestep++;


        // *
        // * Step synchronize - wait for next step (if not timed out already)
        // *

        uint32_t microseconds = pogobot_stopwatch_get_elapsed_microseconds( &(mystopwatch) );

        if (microseconds < 1000000 / FQCY)
        {
            pogobot_led_setColors(0,200,0,1);
            pogobot_led_setColors(0,0,0,1);
            msleep( (1000000 / FQCY - microseconds ) / 1000 ); // wait for next step.
        }
        else
        {
            pogobot_led_setColors(200,0,0,1);
            pogobot_led_setColors(0,0,0,1); 
            // too slow. Continue directly to next step.
        }
    }

    // run terminated -- wait to ensure everyone stopped
    for (int i=0; i<5; i++){
        pogobot_led_setColors(0,0,0,i);
    }
    msleep(5000);

    pogobot_led_setColor(0,8,0);


    return 0;
}